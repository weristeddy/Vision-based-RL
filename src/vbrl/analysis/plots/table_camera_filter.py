from __future__ import annotations

import argparse
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import read_csv, write_csv
from vbrl.analysis.camera_filter import paths
from vbrl.analysis.plots.common import output

OUTPUT = output("features/mechanism", "table_camera_filter")
IMAGES = ("twin", "original", "filtered")
COLUMNS = {
  "position_error_mm": "Position (mm)",
  "hinge_1_error_deg": r"Hinge 1 ($^\circ$)",
  "hinge_2_error_deg": r"Hinge 2 ($^\circ$)",
  "action_gap": "Action gap",
}


def summary() -> list[dict]:
  path = paths()["measures"]
  if not path.is_file():
    return []
  rows = read_csv(path)
  out = []
  for variant in style.VARIANTS:
    mine = [r for r in rows if r["variant"] == variant]
    for image in IMAGES:
      values = {r["measure"]: float(r["mean"]) for r in mine if r["image"] == image}
      if values:
        out.append({"variant": variant, "image": image, **values})
  return out


def build() -> Any:
  table = summary()
  if not table:
    return None
  colour = read_csv(paths()["colors"])
  note = ", ".join(
    f"{r['part']} {r['channel']} {float(r['mean']):.2f} "
    f"(training percentile {float(r['training_percentile']):.0f}, {r['image']})"
    for r in colour
    if r["part"] != "gain" and r["channel"] == "saturation"
  )
  lines = [
    r"\begin{tabular}{ll" + "c" * len(COLUMNS) + "}",
    r"\toprule",
    "Variant & Image & " + " & ".join(COLUMNS.values()) + r" \\",
    r"\midrule",
  ]
  for r in table:
    cells = [
      "--" if k not in r else f"{r[k]:.2f}" if k == "action_gap" else f"{r[k]:.0f}"
      for k in COLUMNS
    ]
    lines.append(
      f"{style.VARIANTS[r['variant']].name} & {r['image']} & "
      + " & ".join(cells)
      + r" \\"
    )
  lines += [r"\bottomrule", r"\end{tabular}", f"% {note}", ""]
  write_csv(OUTPUT.with_suffix(".csv"), table)
  OUTPUT.with_suffix(".tex").write_text("\n".join(lines))
  return OUTPUT.with_suffix(".tex")


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="Chain recordings corrected to Push-T's camera colors."
  ).parse_args(argv)
  print(build())


if __name__ == "__main__":
  main()
