from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

CM = 1 / 2.54
FULL_WIDTH = 15.0 * CM
HALF_WIDTH = 7.3 * CM

TICK_SIZE = 8
LABEL_SIZE = 9
PANEL_SIZE = 9
LINE_WIDTH = 1.0
MEAN_LINE_WIDTH = 2.0
MARKER_SIZE = 3.5
BAND_ALPHA = 0.15
CURVE_WIDTH = 1.3
SPINE_OFFSET = 3
GRID_COLOR = "#e4e3df"
AXIS_COLOR = "#52514e"
INK = "#0b0b0b"
TEACHER_COLOR = "#7f7f7f"
TEACHER_LINE = {"color": "#3d3d3a", "lw": 1.0, "ls": (0, (4, 2))}

VALUE_CMAP = "viridis"
CHANGE_CMAP = "RdBu"
SWEEP_CMAP = "cividis"


@dataclass(frozen=True)
class Variant:
  name: str
  color: str
  marker: str
  appendix: bool = False


# Colors are the fixed ones of final_evaluation.ENCODERS.
VARIANTS = {
  "NatureCnn-FlattenRelu": Variant("Scratch CNN", "#e87ba4", "o"),
  "CompactVit-Svea": Variant("Scratch ViT", "#008300", "s"),
  "R3MResNet50-Global": Variant("R3M", "#eda100", "^"),
  "R3MResNet50-AfaFull32": Variant("R3M + AFA", "#1baf7a", "v"),
  "R3MResNet50L3-AfaFull16": Variant("R3M L3 + AFA", "#8c564b", "D"),
  "DinoV2ViTS14-Global": Variant("DINOv2", "#eb6834", "P"),
  "DinoV2ViTS14-AfaFull6": Variant("DINOv2 + AFA", "#2a78d6", "X"),
  "DinoV3ViTS16-AfaFull6": Variant("DINOv3 + AFA", "#6250d6", "*", appendix=True),
}
MAIN_VARIANTS = tuple(k for k, v in VARIANTS.items() if not v.appendix)


@dataclass(frozen=True)
class Task:
  name: str
  wandb: str
  marker: str


TASKS = {
  "lift_cube": Task("Cube Lifting", "LiftCube", "o"),
  "push_t": Task("Push-T", "PushT", "s"),
  "push_chain": Task("Chain Pushing", "PushChain3", "^"),
}
TASK_OF_WANDB = {t.wandb: k for k, t in TASKS.items()}

SCENE_NAMES = {
  "training": "Training",
  "wood049": "Reference",
  "real_table": "Real table",
  "marble019": "Marble",
  "ood_light": "Light",
  "object_color_sweep": "Object color",
  "goal_color_sweep": "Goal color",
  "colour_swap": "Color swap",
}

RESULTS = Path("reports/results")
ANALYSIS = Path("artifacts/analysis")


def variants_for(present: Any, appendix: bool = False) -> list[str]:
  keep = set(present)
  return [k for k, v in VARIANTS.items() if k in keep and (appendix or not v.appendix)]


def setup() -> Any:
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  plt.rcParams.update(
    {
      "font.family": "serif",
      "font.serif": ["cmr10"],
      "mathtext.fontset": "cm",
      "axes.formatter.use_mathtext": True,
      "axes.unicode_minus": False,
      "font.size": TICK_SIZE,
      "axes.labelsize": LABEL_SIZE,
      "xtick.labelsize": TICK_SIZE,
      "ytick.labelsize": TICK_SIZE,
      "legend.fontsize": TICK_SIZE,
      "legend.frameon": False,
      "axes.linewidth": 0.6,
      "axes.edgecolor": AXIS_COLOR,
      "axes.labelcolor": INK,
      "axes.spines.top": False,
      "axes.spines.right": False,
      "axes.titlesize": PANEL_SIZE,
      "xtick.color": AXIS_COLOR,
      "ytick.color": AXIS_COLOR,
      "xtick.labelcolor": INK,
      "ytick.labelcolor": INK,
      "xtick.major.width": 0.6,
      "ytick.major.width": 0.6,
      "xtick.major.size": 2.5,
      "ytick.major.size": 2.5,
      "grid.color": GRID_COLOR,
      "grid.linewidth": 0.5,
      "lines.linewidth": LINE_WIDTH,
      "lines.markersize": MARKER_SIZE,
      "pdf.fonttype": 42,
      "ps.fonttype": 42,
      "savefig.bbox": "tight",
      "savefig.pad_inches": 0.02,
      "image.interpolation": "none",
    }
  )
  return plt


def hgrid(axis: Any) -> None:
  axis.grid(axis="y")
  axis.set_axisbelow(True)


def clean_axes(axis: Any) -> None:
  hgrid(axis)
  for side in ("left", "bottom"):
    axis.spines[side].set_position(("outward", SPINE_OFFSET))
  axis.tick_params(direction="out")


def panel_label(axis: Any, letter: str, text: str = "") -> None:
  label = f"({letter})" + (f" {text}" if text else "")
  axis.set_title(label, loc="left", fontsize=PANEL_SIZE, color=INK, pad=4)


def save(figure: Any, path: Path) -> Path:
  import matplotlib.pyplot as plt

  path.parent.mkdir(parents=True, exist_ok=True)
  figure.savefig(path.with_suffix(".pdf"))
  plt.close(figure)
  return path.with_suffix(".pdf")


def text_color(rgba: Any) -> str:
  red, green, blue = rgba[:3]
  return "white" if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.45 else INK


__all__ = [
  "ANALYSIS",
  "BAND_ALPHA",
  "CHANGE_CMAP",
  "CM",
  "CURVE_WIDTH",
  "FULL_WIDTH",
  "HALF_WIDTH",
  "MAIN_VARIANTS",
  "RESULTS",
  "SCENE_NAMES",
  "SWEEP_CMAP",
  "TASKS",
  "TASK_OF_WANDB",
  "TEACHER_COLOR",
  "VALUE_CMAP",
  "TEACHER_LINE",
  "VARIANTS",
  "clean_axes",
  "hgrid",
  "panel_label",
  "save",
  "setup",
  "text_color",
  "variants_for",
]
