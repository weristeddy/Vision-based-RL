from __future__ import annotations

import argparse
from typing import Any

from vbrl.analysis.plots import (
  fig_appearance,
  fig_background,
  fig_blur,
  fig_causes,
  fig_color_grid,
  fig_feature_overview,
  fig_foreground_split,
  fig_heldout_absolute,
  fig_heldout_change,
  fig_learning_curves,
  fig_misalignment,
  fig_probes,
  fig_saliency_all,
  fig_saliency_example,
  fig_sim_vs_real,
  predictors,
  table_features,
  table_jaccard,
  table_main,
  table_pairs,
  table_probe_models,
  table_rho,
)

# fig_saliency needs pairs chosen by hand; fig_prediction waits for round two.
STEPS = (
  fig_learning_curves,
  table_main,
  fig_sim_vs_real,
  fig_heldout_change,
  fig_heldout_absolute,
  fig_color_grid,
  fig_probes,
  fig_causes,
  fig_feature_overview,
  table_jaccard,
  table_features,
  table_pairs,
  table_probe_models,
  fig_saliency_all,
  fig_saliency_example,
  fig_blur,
  fig_background,
  fig_foreground_split,
  fig_misalignment,
  fig_appearance,
  predictors,
  table_rho,
)


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(description="Rebuild every figure and table from the CSVs.")
  for step in STEPS:
    step.main([])


if __name__ == "__main__":
  main()
