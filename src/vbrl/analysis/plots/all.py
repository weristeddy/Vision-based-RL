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
  fig_features,
  fig_foreground_split,
  fig_heldout_absolute,
  fig_heldout_change,
  fig_jaccard,
  fig_learning_curves,
  fig_misalignment,
  fig_probes,
  fig_saliency,
  fig_saliency_all,
  fig_sim_vs_real,
  predictors,
  table_features,
  table_features_appendix,
  table_jaccard,
  table_jaccard_layers,
  table_lift_parts,
  table_main,
  table_pairs,
  table_probe_components,
  table_probe_models,
  table_rho,
  table_saliency_parts,
)

# fig_prediction waits for round two.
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
  fig_features,
  table_features_appendix,
  fig_jaccard,
  table_jaccard,
  table_saliency_parts,
  table_lift_parts,
  table_jaccard_layers,
  table_features,
  table_pairs,
  table_probe_models,
  table_probe_components,
  fig_saliency_all,
  fig_saliency,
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
