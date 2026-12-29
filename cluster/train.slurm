#!/usr/bin/env bash
#SBATCH --job-name=vbrl-train
#SBATCH --output=artifacts/slurm/%x-%j.out

set -euo pipefail

SCRIPT_DIR="${VBRL_CLUSTER_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO="${VBRL_REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
CONTAINER_REPO="/workspace/vision-based-rl"
MODEL_ROOT="${VBRL_MODEL_ROOT:-/opt/vbrl-models}"
PROFILE="${1:?First argument must be a cluster profile name}"
shift

if [[ "${MODEL_ROOT}" != /* ]]; then
  echo "VBRL_MODEL_ROOT must be absolute; got ${MODEL_ROOT}" >&2
  exit 2
fi
MODEL_BIND_ARGS=()
if [[ "${MODEL_ROOT}" != "/opt/vbrl-models" ]]; then
  if [[ ! -d "${MODEL_ROOT}" ]]; then
    echo "VBRL_MODEL_ROOT does not exist: ${MODEL_ROOT}" >&2
    exit 2
  fi
  MODEL_BIND_ARGS=(--bind "${MODEL_ROOT}:${MODEL_ROOT}")
fi

PROFILE_FILE="${SCRIPT_DIR}/profiles/${PROFILE}.conf"
if [[ ! -f "${PROFILE_FILE}" ]]; then
  echo "Unknown cluster profile: ${PROFILE}" >&2
  exit 2
fi
source "${PROFILE_FILE}"

case "${GPU_COUNT:-}" in
  1|4) ;;
  *)
    echo "Training profiles must request one or four GPUs; got ${GPU_COUNT:-unset}" >&2
    exit 2
    ;;
esac

CONTAINER_PATH="${REPO}/${CONTAINER_IMAGE:-rl.sif}"
if [[ ! -f "${CONTAINER_PATH}" ]]; then
  echo "Container not found: ${CONTAINER_PATH}" >&2
  exit 1
fi

RUNTIME_DIR=""
if [[ -f /etc/slurm/local_job_dir.sh ]]; then
  RUNTIME_DIR="$(source /etc/slurm/local_job_dir.sh >&2; echo "${LOCAL_JOB_DIR:-}")" || true
fi
if [[ -z "${RUNTIME_DIR}" ]] || ! mkdir -p "${RUNTIME_DIR}" 2>/dev/null; then
  echo "No LOCAL_JOB_DIR on $(hostname); /tmp is not allowed. Resubmit with --exclude $(hostname)." >&2
  exit 1
fi
TORCHRUNX_DIR="${RUNTIME_DIR}/torchrunx"
WARP_DIR="${RUNTIME_DIR}/warp"
TMP_DIR="${RUNTIME_DIR}/tmp"
mkdir -p "${TORCHRUNX_DIR}" "${WARP_DIR}" "${TMP_DIR}"

HOST_CA_BUNDLE="${SSL_CERT_FILE:-}"
if [[ -z "${HOST_CA_BUNDLE}" || ! -f "${HOST_CA_BUNDLE}" ]]; then
  for candidate in \
    /etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem \
    /etc/ssl/certs/ca-certificates.crt; do
    if [[ -f "${candidate}" ]]; then
      HOST_CA_BUNDLE="${candidate}"
      break
    fi
  done
fi
CA_ENV_ARGS=()
if [[ -n "${HOST_CA_BUNDLE}" && -f "${HOST_CA_BUNDLE}" ]]; then
  JOB_CA_BUNDLE="${RUNTIME_DIR}/cluster-ca-bundle.pem"
  cp -- "${HOST_CA_BUNDLE}" "${JOB_CA_BUNDLE}"
  chmod 0444 "${JOB_CA_BUNDLE}"
  CA_ENV_ARGS=(
    --env "SSL_CERT_FILE=${JOB_CA_BUNDLE}"
    --env "REQUESTS_CA_BUNDLE=${JOB_CA_BUNDLE}"
    --env "CURL_CA_BUNDLE=${JOB_CA_BUNDLE}"
  )
  echo "[TLS] using host CA bundle inside container: ${JOB_CA_BUNDLE}"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  mapfile -t GPU_NAMES < <(nvidia-smi --query-gpu=name --format=csv,noheader)
  if [[ -n "${REQUIRE_CUDA_DEVICE_SUBSTRING:-}" ]]; then
    for gpu_name in "${GPU_NAMES[@]}"; do
      if [[ "${gpu_name}" != *"${REQUIRE_CUDA_DEVICE_SUBSTRING}"* ]]; then
        echo "Expected ${REQUIRE_CUDA_DEVICE_SUBSTRING} GPU, found ${gpu_name}" >&2
        exit 1
      fi
    done
  fi
fi

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "NoDevFiles" ]]; then
  IFS=',' read -r -a VISIBLE_GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
  if [[ "${#VISIBLE_GPU_IDS[@]}" -ne "${GPU_COUNT}" ]]; then
    echo "Expected ${GPU_COUNT} CUDA_VISIBLE_DEVICES entries; got ${CUDA_VISIBLE_DEVICES}" >&2
    exit 1
  fi
fi

[[ $# -ge 1 ]] || { echo "Training requires a registered MJLab task ID." >&2; exit 2; }
IFS=',' read -r -a TASK_IDS <<<"$1"
shift
TRAIN_ARGS=("$@")
[[ "${GPU_COUNT}" == "1" ]] || TRAIN_ARGS+=(--gpu-ids all)
[[ " $*" == *" --env.scene.num-envs"* ]] || TRAIN_ARGS+=(--env.scene.num-envs 1024)
if [[ " $*" == *" --gpu-ids"* ]]; then
  echo "The launcher owns --gpu-ids; it follows the Slurm allocation." >&2
  exit 2
fi

run_container() {
  apptainer exec --nv \
    "${CA_ENV_ARGS[@]}" \
    --env "MUJOCO_GL=egl" \
    --env "PYTHONNOUSERSITE=1" \
    --env "PYTHONUNBUFFERED=1" \
    --env "PYTHONPATH=${CONTAINER_REPO}/src" \
    --env "VBRL_REPO_ROOT=${CONTAINER_REPO}" \
    --env "VBRL_MODEL_ROOT=${MODEL_ROOT}" \
    --env "TORCHRUNX_LOG_DIR=${TORCHRUNX_DIR}" \
    --env "WARP_CACHE_PATH=${WARP_DIR}" \
    --env "TMPDIR=${TMP_DIR}" \
    --env "TMP=${TMP_DIR}" \
    --env "TEMP=${TMP_DIR}" \
    --bind "${REPO}:${CONTAINER_REPO}" \
    --bind "${RUNTIME_DIR}:${RUNTIME_DIR}" \
    "${MODEL_BIND_ARGS[@]}" \
    "${CONTAINER_PATH}" \
    bash -lc 'cd /workspace/vision-based-rl; exec python -m vbrl.scripts.train "$@"' \
    bash "$@"
}

SEEDS="${VBRL_SEEDS:-1}"
STATUS=0
for task in "${TASK_IDS[@]}"; do
  if [[ "${SEEDS}" == "1" ]]; then
    echo "[TASKS] ${task}"
    run_container "${task}" "${TRAIN_ARGS[@]}" || STATUS=$?
    continue
  fi
  for seed in $(seq 1 "${SEEDS}"); do
    echo "[TASKS] ${task}, seed ${seed} of ${SEEDS}: --agent.seed $((seed * 1000))"
    run_container "${task}" "${TRAIN_ARGS[@]}" --agent.seed "$((seed * 1000))" \
      || STATUS=$?
  done
done
exit "${STATUS}"
