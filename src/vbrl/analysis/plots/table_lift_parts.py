from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.features_common import pick, summary
from vbrl.analysis.plots.table_saliency_parts import data

OUTPUT = output("features/hirescam", "table_lift_parts")
TASK = "lift_cube"
# Where the top pixels (as many as the mask has) fall: the Jaccard's rise from
# twin to real comes from the gripper, not from the cube or the mask.
PARTS = (("gripper", "Gripper"), ("object", "Cube"), ("outside", "Outside the mask"))
IMAGES = (("sim_twin", "twin"), ("real", "real"))


def rows() -> list[dict]:
  parts, jaccard = data(TASK), summary(TASK, "jaccard")
  out = []
  for variant in style.variants_for({r["variant"] for r in parts}):
    for image, _ in IMAGES:
      found = pick(jaccard, variant=variant, image=image)
      row: dict[str, Any] = {
        "variant": variant,
        "image": image,
        "jaccard": float(found["mean"]) if found else float("nan"),
      }
      for part, _ in PARTS:
        value = pick(
          parts, variant=variant, image=image, part=part, measure="top_share"
        )
        row[f"top_share_{part}"] = float(value["mean"]) if value else float("nan")
      row["mask_pixels"] = float(parts[0]["mask_pixels"])
      out.append(row)
  return out


def latex(table: list[dict]) -> str:
  header = " & ".join(name for _, name in PARTS)
  lines = [
    r"% Cube Lifting; share of the top pixels on each part (%), twin $\to$ real",
    r"\begin{tabular}{l" + "c" * (len(PARTS) + 1) + "}",
    r"\toprule",
    rf"Variant & Jaccard & {header} \\",
    r"\midrule",
  ]
  for variant in dict.fromkeys(r["variant"] for r in table):
    twin, real = (
      next(r for r in table if (r["variant"], r["image"]) == (variant, image))
      for image, _ in IMAGES
    )
    cells = [f"{twin['jaccard']:.2f} $\\to$ {real['jaccard']:.2f}"] + [
      f"{100 * twin[f'top_share_{p}']:.0f} $\\to$ {100 * real[f'top_share_{p}']:.0f}"
      for p, _ in PARTS
    ]
    lines.append(f"{style.VARIANTS[variant].name} & " + " & ".join(cells) + r" \\")
  lines += [r"\bottomrule", r"\end{tabular}", ""]
  return "\n".join(lines)


def build(path: Path = OUTPUT) -> Path:
  table = rows()
  write_csv(path.with_suffix(".csv"), table)
  path.with_suffix(".tex").write_text(latex(table))
  return path.with_suffix(".tex")


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Cube Lifting: where the top pixels fall, twin and real."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(build(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
