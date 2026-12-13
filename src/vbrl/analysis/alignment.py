from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.behavior import write_csv
from vbrl.analysis.dataset import MIN_PIXELS, REFERENCE, folder, render_set
from vbrl.analysis.distance import cosine_distance
from vbrl.analysis.feature_analysis import _read, _write
from vbrl.analysis.mechanism import (
  DILATION_PX,
  OUT,
  _fingerprint,
  _ratio_row,
  _row,
  condition_features,
  dilate,
  reference,
)
from vbrl.analysis.pairs import States, gripper_centres
from vbrl.analysis.plot_style import ANALYSIS, TASKS

# Offsets of the rendered object and gripper center, in mm.
OFFSETS_MM = {"object": (1.0, 2.0, 5.0, 10.0), "arm": (2.0, 5.0, 10.0, 20.0)}
SHIFTS_PX = (1, 2, 4)
SEED = 0
# Search window for the shift that best aligns a twin mask with the real one.
SEARCH_PX = 15
# Pairs whose real part, once aligned, overlaps the twin's at least this much carry
# the aligned-paste comparison.
ALIGNED_MIN_IOU = 0.6
ERODE_PX = 2
JOINT_STEP = 1e-4
ARM_JOINTS = 6
# The real arm's mask: Segment Anything prompted with the twin's arm (arm_mask).
ARM_SEGMENTATION = "sam"


def segment_object(task: str, image: Any) -> Any:
  from vbrl.analysis.dataset import _wrist_red
  from vbrl.rig.measure import colour_masks, view_for

  image = image.transpose(1, 2, 0)
  if task == "lift_cube":
    return _wrist_red(image).astype(bool)
  return colour_masks(view_for(image), image)[0].astype(bool)


def best_shift(observed: Any, model: Any, reach: int = SEARCH_PX) -> tuple:
  # The integer shift (dx, dy) of the model mask that best overlaps the observed
  # one, with the IoU before and after.
  from scipy.signal import correlate

  a, b = observed.astype(np.float32), model.astype(np.float32)
  if a.sum() < MIN_PIXELS or b.sum() < MIN_PIXELS:
    return (np.nan,) * 4
  inter = correlate(a, b, mode="full", method="fft")
  cy, cx = b.shape[0] - 1, b.shape[1] - 1
  window = inter[cy - reach : cy + reach + 1, cx - reach : cx + reach + 1]
  iou = window / (a.sum() + b.sum() - window)
  dy, dx = np.unravel_index(np.argmax(iou), iou.shape)
  return (
    float(dx - reach),
    float(dy - reach),
    float(iou[reach, reach]),
    float(iou.max()),
  )


def _centroid(mask: Any) -> Any:
  ys, xs = np.nonzero(mask)
  return np.array([xs.mean(), ys.mean()]) if len(xs) else np.full(2, np.nan)


def _hsv(images: Any) -> Any:
  import cv2

  rgb = images.transpose(0, 2, 3, 1).astype(np.float32) / 255.0
  return np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2HSV) for x in rgb])


def _ratio(a: float, b: float) -> float:
  # The rendered arm can be fully unsaturated: no ratio then.
  return a / b if b else float("nan")


def _appearance(hsv: Any, mask: Any) -> dict[str, float]:
  if mask.sum() < MIN_PIXELS:
    return {"value": np.nan, "saturation": np.nan, "hue": np.nan}
  h, s, v = (hsv[..., i][mask] for i in range(3))
  angle = np.radians(h)
  hue = np.degrees(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()))
  return {"value": float(v.mean()), "saturation": float(s.mean()), "hue": hue}


def measure(task: str, data: dict) -> list[dict]:
  from vbrl.analysis.arm_mask import arm_masks

  real, twin = data["real"]["obs_camera"], data["real_sim"]["obs_camera"]
  masks = data["real_sim"]
  arms = arm_masks(task)
  rows = []
  for k in range(len(real)):
    hsv_real, hsv_twin = _hsv(real[k : k + 1])[0], _hsv(twin[k : k + 1])[0]
    row = {"pair": k, "trial": str(data["real"]["trial"][k])}
    for part, twin_mask in (
      ("object", masks["object_masks"][k]),
      ("arm", masks["robot_masks"][k]),
    ):
      observed = segment_object(task, real[k]) if part == "object" else arms[k]
      dx, dy, iou0, iou1 = best_shift(observed, twin_mask)
      offset = _centroid(observed) - _centroid(twin_mask)
      row |= {
        f"{part}_centroid_px": float(np.hypot(*offset)),
        f"{part}_shift_dx_px": dx,
        f"{part}_shift_dy_px": dy,
        f"{part}_shift_px": float(np.hypot(dx, dy)),
        f"{part}_iou": iou0,
        f"{part}_iou_aligned": iou1,
        f"{part}_inside_twin": float(
          (observed & dilate(twin_mask[None], DILATION_PX)[0]).sum()
          / max(observed.sum(), 1)
        ),
      }
      inner = dilate(~observed[None], ERODE_PX)[0]
      inner_twin = dilate(~twin_mask[None], ERODE_PX)[0]
      seen = _appearance(hsv_real, observed & ~inner)
      model = _appearance(hsv_twin, twin_mask & ~inner_twin)
      row |= {
        f"{part}_value_ratio": _ratio(seen["value"], model["value"]),
        f"{part}_value_difference": seen["value"] - model["value"],
        f"{part}_saturation_ratio": _ratio(seen["saturation"], model["saturation"]),
        f"{part}_saturation_difference": seen["saturation"] - model["saturation"],
        f"{part}_hue_difference_deg": float(
          (seen["hue"] - model["hue"] + 180) % 360 - 180
        ),
      }
    rows.append(row)
  return rows


def moved_objects(objects: Any, delta_mm: float, rng: Any) -> Any:
  angle = rng.uniform(0, 2 * np.pi, len(objects))
  out = np.array(objects, dtype=float)
  out[:, 0] += delta_mm / 1000 * np.cos(angle)
  out[:, 1] += delta_mm / 1000 * np.sin(angle)
  return out


def moved_joints(joints: Any, delta_mm: float, rng: Any) -> tuple[Any, Any]:
  # Small random joint changes, scaled so the gripper center moves delta_mm, upward
  # so the fingers stay out of the table.
  joints = np.asarray(joints, dtype=float)
  start = gripper_centres(joints)[0]
  jacobian = np.stack(
    [
      (gripper_centres(joints + JOINT_STEP * np.eye(joints.shape[1])[j])[0] - start)
      / JOINT_STEP
      for j in range(ARM_JOINTS)
    ],
    -1,
  )
  direction = rng.normal(size=(len(joints), ARM_JOINTS))
  direction /= np.linalg.norm(direction, axis=1, keepdims=True)
  step = np.einsum("nij,nj->ni", jacobian, direction)
  direction[step[:, 2] < 0] *= -1
  scale = delta_mm / 1000 / np.linalg.norm(step, axis=1)
  moved = joints.copy()
  for _ in range(2):
    moved[:, :ARM_JOINTS] = joints[:, :ARM_JOINTS] + scale[:, None] * direction
    actual = np.linalg.norm(gripper_centres(moved)[0] - start, axis=1)
    scale *= delta_mm / 1000 / actual
  moved[:, :ARM_JOINTS] = joints[:, :ARM_JOINTS] + scale[:, None] * direction
  return moved, 1000 * np.linalg.norm(gripper_centres(moved)[0] - start, axis=1)


def _render(task: str, states: States) -> dict[str, Any]:
  return render_set(task, REFERENCE, states, rig=True, fixed_appearance=True)


def offset_renders(task: str, force: bool) -> dict[str, Path]:
  # The pairs' twins with one fixed appearance, the object or the arm moved; all
  # pairs in one pass in their order, so each pair keeps its appearance.
  root = ANALYSIS / task / "mechanism" / "renders"
  root.mkdir(parents=True, exist_ok=True)
  real = np.load(folder(task) / "real.npz")
  states = States(real["joints"], real["objects"], real["goals"])
  stored = np.load(folder(task) / "real_sim_rig_fixed.npz")["obs_camera"]
  paths = {"base": root / "base.npz"}
  if force or not paths["base"].is_file():
    base = _render(task, states)
    if not np.array_equal(base["obs_camera"], stored):
      raise RuntimeError(f"{task}: the re-render differs from the fixed twins.")
    np.savez_compressed(
      paths["base"],
      obs_camera=base["obs_camera"],
      object_masks=base["object_masks"],
      robot_masks=base["robot_masks"],
    )
  for part, deltas in OFFSETS_MM.items():
    for delta in deltas:
      name = f"{part}_{delta:g}mm"
      paths[name] = root / f"{name}.npz"
      if paths[name].is_file() and not force:
        continue
      rng = np.random.default_rng([SEED, int(10 * delta), part == "arm"])
      if part == "object":
        moved = States(
          states.joints, moved_objects(states.objects, delta, rng), states.goals
        )
        actual = np.full(len(states), delta)
      else:
        joints, actual = moved_joints(states.joints, delta, rng)
        moved = States(joints, states.objects, states.goals)
      out = _render(task, moved)
      key = "object_masks" if part == "object" else "robot_masks"
      base = np.load(paths["base"])[key]
      shift = np.array(
        [best_shift(m, b)[:2] for m, b in zip(out[key], base, strict=True)]
      )
      np.savez_compressed(
        paths[name],
        obs_camera=out["obs_camera"],
        moved_mm=actual,
        mask_shift_px=np.hypot(*shift.T),
      )
      print(f"{task} render {name}: done", flush=True)
  return paths


def _translate(images: Any, pixels: int, rng: Any) -> Any:
  import cv2

  out = np.empty_like(images)
  axis = rng.integers(0, 2, len(images))
  sign = rng.choice((-1, 1), len(images))
  for k, image in enumerate(images.transpose(0, 2, 3, 1)):
    dx, dy = (sign[k] * pixels, 0) if axis[k] == 0 else (0, sign[k] * pixels)
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    moved = cv2.warpAffine(
      image, matrix, image.shape[1::-1], borderMode=cv2.BORDER_REFLECT
    )
    out[k] = moved.transpose(2, 0, 1)
  return out


def _paste(real: Any, twin: Any, mask: Any, shifts: Any = None) -> Any:
  import cv2

  out = twin.copy()
  for k in range(len(real)):
    source = real[k]
    if shifts is not None and np.isfinite(shifts[k]).all():
      dx, dy = shifts[k]
      matrix = np.float32([[1, 0, -dx], [0, 1, -dy]])
      source = cv2.warpAffine(
        source.transpose(1, 2, 0),
        matrix,
        (source.shape[2], source.shape[1]),
        borderMode=cv2.BORDER_REFLECT,
      ).transpose(2, 0, 1)
    out[k][:, mask[k]] = source[:, mask[k]]
  return out


def makers(task: str, data: dict, renders: dict, offsets: list[dict]) -> dict:
  real, twin = data["real"]["obs_camera"], data["real_sim"]["obs_camera"]
  masks = data["real_sim"]
  arm = dilate(masks["robot_masks"], DILATION_PX)
  obj = dilate(masks["object_masks"], DILATION_PX) & ~arm
  shift = {
    p: np.array([(r[f"{p}_shift_dx_px"], r[f"{p}_shift_dy_px"]) for r in offsets])
    for p in ("arm", "object")
  }
  out: dict[str, Any] = {
    name: (lambda path=path: np.load(path)["obs_camera"])
    for name, path in renders.items()
  }
  for pixels in SHIFTS_PX:
    out[f"image_{pixels}px"] = lambda p=pixels: _translate(
      twin, p, np.random.default_rng([SEED, p])
    )
  out["real_arm"] = lambda: _paste(real, twin, arm)
  out["real_arm_aligned"] = lambda: _paste(real, twin, arm, shift["arm"])
  out["real_object"] = lambda: _paste(real, twin, obj)
  out["real_object_aligned"] = lambda: _paste(real, twin, obj, shift["object"])
  return out


def summary(task: str, offsets: list[dict], renders: dict) -> list[dict]:
  rows = []

  def add(part: str, measure: str, values: Any, unit: str) -> None:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
      return
    rows.append(
      {
        "task": task,
        "part": part,
        "measure": measure,
        "unit": unit,
        "median": float(np.median(values)),
        "p10": float(np.percentile(values, 10)),
        "p90": float(np.percentile(values, 90)),
        "pairs": len(values),
      }
    )

  for part in ("object", "arm"):

    def get(key: str, p: str = part) -> Any:
      return np.array([r[f"{p}_{key}"] for r in offsets], float)

    add(part, "centroid offset", get("centroid_px"), "px")
    add(part, "best-shift offset", get("shift_px"), "px")
    add(part, "IoU", get("iou"), "")
    add(part, "IoU after the best shift", get("iou_aligned"), "")
    add(part, "real part inside the twin's (dilated)", get("inside_twin"), "")
    # The rendered arm is nearly black: ratios explode and its hue means nothing;
    # differences (HSV value and saturation, 0-1) for both parts.
    add(part, "brightness real - twin", get("value_difference"), "HSV value")
    add(part, "saturation real - twin", get("saturation_difference"), "HSV")
    if part == "object":
      add(part, "brightness real / twin", get("value_ratio"), "")
      add(part, "saturation real / twin", get("saturation_ratio"), "")
      add(part, "hue real - twin", get("hue_difference_deg"), "deg")
    largest = max(OFFSETS_MM[part])
    scale = np.load(renders[f"{part}_{largest:g}mm"])
    # On the wrist camera the arm moves the camera: its fingers stay put (0 px/mm).
    px_per_mm = scale["mask_shift_px"] / scale["moved_mm"]
    px_per_mm[px_per_mm <= 0] = np.nan
    add(part, "twin px per mm", px_per_mm, "px/mm")
    add(part, "best-shift offset", get("shift_px") / px_per_mm, "mm")
  return rows


def _distance_rows(
  task: str, variant: str, kind: str, delta: Any, d: Any, d_state: Any, trials: Any
) -> list[dict]:
  return [
    {"perturbation": kind, "delta": delta, **row}
    for row in (
      _row(task, variant, "D", d, trials),
      _ratio_row(task, variant, "D / D_state", d, d_state, trials),
    )
  ]


def feature_rows(task: str, feats: dict, refs: dict, offsets: list[dict]) -> list:
  trials = np.load(folder(task) / "real.npz")["trial"].astype(str)
  everything = np.ones(len(trials), bool)
  aligned = {
    p: np.array([r[f"{p}_iou_aligned"] >= ALIGNED_MIN_IOU for r in offsets])
    for p in ("arm", "object")
  }
  rows = []
  for variant, f in feats.items():
    ref = refs[variant]
    checks = [
      (part, delta, f[f"{part}_{delta:g}mm"], f["base"], everything)
      for part, deltas in OFFSETS_MM.items()
      for delta in deltas
    ]
    checks += [
      ("image", pixels, f[f"image_{pixels}px"], ref["twin"], everything)
      for pixels in SHIFTS_PX
    ]
    checks.append(("real", "", ref["real"], ref["twin"], everything))
    for part in ("arm", "object"):
      keep = aligned[part]
      checks += [
        (f"real_{part}", "all pairs", f[f"real_{part}"], ref["twin"], everything),
        (f"real_{part}", "unaligned", f[f"real_{part}"], ref["twin"], keep),
        (f"real_{part}", "aligned", f[f"real_{part}_aligned"], ref["twin"], keep),
      ]
    for kind, delta, changed, base, pick in checks:
      d = cosine_distance(base, changed)
      rows += _distance_rows(
        task, variant, kind, delta, d[pick], ref["d_state"][pick], trials[pick]
      )
  return rows


def analyse(task: str, force: bool) -> list[Path]:
  paths = {k: OUT / f"{k}_{task}.csv" for k in ("offsets", "misalignment")}
  if all(p.is_file() for p in paths.values()) and not force:
    return []
  root = folder(task)
  data = {n: dict(np.load(root / f"{n}.npz")) for n in ("real", "real_sim")}
  pairs_path = OUT / f"offsets_pairs_{task}.csv.gz"
  if force or not pairs_path.is_file():
    offsets = measure(task, data)
    _write(pairs_path, offsets)
  else:
    offsets = [
      {k: v if k == "trial" else float(v) for k, v in r.items()}
      for r in _read(pairs_path)
    ]
  print(f"{task}: offsets measured", flush=True)
  renders = offset_renders(task, force)
  stamp = f"{_fingerprint(data)}-{DILATION_PX}-{SEED}-{ARM_SEGMENTATION}"
  feats = condition_features(
    task, "alignment", stamp, makers(task, data, renders, offsets), force
  )
  refs = reference(task)
  write_csv(paths["offsets"], summary(task, offsets, renders))
  write_csv(paths["misalignment"], feature_rows(task, feats, refs, offsets))
  return [*paths.values(), pairs_path]


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Real misalignment of the pairs and the features' reaction to it."
  )
  parser.add_argument("--task", choices=TASKS, action="append")
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args(argv)
  for task in args.task or TASKS:
    for path in analyse(task, args.force):
      print(path)


if __name__ == "__main__":
  main()


__all__ = ["OFFSETS_MM", "SHIFTS_PX", "analyse", "best_shift", "measure"]
