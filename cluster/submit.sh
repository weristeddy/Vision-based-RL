#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${VBRL_REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
export VBRL_CLUSTER_DIR="${SCRIPT_DIR}"
export VBRL_REPO_ROOT="${REPO}"
PROFILE="a100"
USE_FALLBACK="0"
DEPENDENCY=""
EXCLUDE=""
RESERVATION=""
SEEDS="1"

usage() {
  command cat <<'EOF'
Usage:
  bash cluster/submit.sh --profile a100 -- TASK_ID [native MJLab options ...]
  bash cluster/submit.sh --profile a100 --dependency afterany:<job-id> -- TASK_ID
  bash cluster/submit.sh --profile b200 --exclude node-a,node-b -- TASK_ID
  bash cluster/submit.sh --profile b200 --reservation NAME -- TASK_ID
  bash cluster/submit.sh --profile b200 --seeds 3 -- TASK_ID --label NAME
  bash cluster/submit.sh --profile a100 --seeds 3 -- TASK_A,TASK_B --label NAME

Profiles: a100, b200, testing, a100-single, b200-single, ber-testing

A four-GPU profile receives four GPUs, owns --gpu-ids, and defaults to 1,024
environments per rank; --env.scene.num-envs sets the per-rank count. A *-single
profile receives one GPU and defaults to 1,024 environments. mjlab runs a single
GPU in-process, with no torchrunx launcher.

The first training argument is a registered MJLab task ID, or several separated
by commas, which train one after another in the same job with the same options;
remaining arguments pass unchanged to the native MJLab/Tyro CLI.

--seeds N trains seeds 1..N one after another in one job on the same GPUs, on
any profile, each run evaluated and uploaded as usual; with several task IDs,
every seed of one task runs before the next task. The runs use
--agent.seed 1000, 2000, ... and require --label, which names the W&B group the
seeds share; use one label per configuration.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      [[ $# -ge 2 ]] || { echo "--profile requires a value" >&2; exit 2; }
      PROFILE="$2"
      shift 2
      ;;
    --fallback)
      USE_FALLBACK="1"
      shift
      ;;
    --dependency)
      [[ $# -ge 2 ]] || { echo "--dependency requires a value" >&2; exit 2; }
      DEPENDENCY="$2"
      shift 2
      ;;
    --exclude)
      [[ $# -ge 2 ]] || { echo "--exclude requires a node list" >&2; exit 2; }
      EXCLUDE="$2"
      shift 2
      ;;
    --reservation)
      [[ $# -ge 2 ]] || { echo "--reservation requires a reservation name" >&2; exit 2; }
      RESERVATION="$2"
      shift 2
      ;;
    --seeds)
      [[ $# -ge 2 ]] || { echo "--seeds requires a positive integer" >&2; exit 2; }
      SEEDS="$2"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      echo "Unknown launcher option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -n "${DEPENDENCY}" \
  && ! "${DEPENDENCY}" =~ ^(after|afterany|afterok|afternotok):[0-9]+(:[0-9]+)*$ ]]; then
  echo "Unsupported dependency expression: ${DEPENDENCY}" >&2
  exit 2
fi
if [[ ! "${SEEDS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "--seeds must be a positive integer; got ${SEEDS}" >&2
  exit 2
fi
if [[ "${SEEDS}" != "1" ]]; then
  HAS_LABEL="0"
  for argument in "$@"; do
    case "${argument}" in
      --label|--label=*) HAS_LABEL="1" ;;
      --agent.seed|--agent.seed=*)
        echo "--seeds sets --agent.seed for each run; do not pass it." >&2
        exit 2
        ;;
    esac
  done
  [[ "${HAS_LABEL}" == "1" ]] || {
    echo "--seeds requires --label: it names the W&B group the seeds share." >&2
    exit 2
  }
fi
[[ $# -ge 1 && "$1" != --* ]] || {
  echo "The first training argument must be a registered task ID." >&2
  exit 2
}

PROFILE_FILE="${SCRIPT_DIR}/profiles/${PROFILE}.conf"
[[ -f "${PROFILE_FILE}" ]] || { echo "Unknown cluster profile: ${PROFILE}" >&2; exit 2; }
source "${PROFILE_FILE}"

: "${PARTITION:?Profile must set PARTITION}"
: "${CPUS_PER_TASK:?Profile must set CPUS_PER_TASK}"
: "${MEMORY:?Profile must set MEMORY}"
: "${TIME_LIMIT:?Profile must set TIME_LIMIT}"
: "${GPU_COUNT:?Profile must set GPU_COUNT}"
case "${GPU_COUNT}" in
  1|4) ;;
  *)
    echo "Training profiles must request one or four GPUs; got ${GPU_COUNT}" >&2
    exit 2
    ;;
esac

SELECTED_PARTITION="${PARTITION}"
SELECTED_ACCOUNT="${ACCOUNT:-}"
if [[ "${USE_FALLBACK}" == "1" ]]; then
  : "${FALLBACK_PARTITION:?Profile ${PROFILE} has no fallback partition}"
  SELECTED_PARTITION="${FALLBACK_PARTITION}"
  SELECTED_ACCOUNT="${FALLBACK_ACCOUNT:-}"
fi

mkdir -p "${REPO}/artifacts/slurm"
export VBRL_SEEDS="${SEEDS}"
SBATCH_ARGS=(
  --nodes=1
  --ntasks=1
  --gpus="${GPU_COUNT}"
  --cpus-per-task="${CPUS_PER_TASK}"
  --mem="${MEMORY}"
  --time="${TIME_LIMIT}"
  --partition="${SELECTED_PARTITION}"
  --output="${REPO}/artifacts/slurm/%x-%j.out"
  --export=ALL
  --job-name=vbrl-train
)
[[ -z "${SELECTED_ACCOUNT}" ]] || SBATCH_ARGS+=(--account="${SELECTED_ACCOUNT}")
[[ -z "${DEPENDENCY}" ]] || SBATCH_ARGS+=(--dependency="${DEPENDENCY}")
[[ -z "${EXCLUDE}" ]] || SBATCH_ARGS+=(--exclude="${EXCLUDE}")
[[ -z "${RESERVATION}" ]] || SBATCH_ARGS+=(--reservation="${RESERVATION}")

exec sbatch "${SBATCH_ARGS[@]}" "${SCRIPT_DIR}/train.slurm" "${PROFILE}" "$@"
