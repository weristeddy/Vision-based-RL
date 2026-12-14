from __future__ import annotations

import argparse
from typing import Any

from vbrl.analysis.plots import (
  fig_appearance,
  fig_background,
  fig_blur,
  fig_causes,
  fig_chain_fits,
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
  fig_real_rollouts,
  fig_saliency,
  fig_saliency_all,
  fig_seeds,
  fig_sim_vs_real,
  predictors,
  table_arm_cables,
  table_attribution,
  table_camera_filter,
  table_color_tests,
  table_colors,
  table_control,
  table_coverage,
  table_error_tolerance,
  table_failure_modes,
  table_features,
  table_features_appendix,
  table_hinge_coverage,
  table_jaccard,
  table_jaccard_layers,
  table_lift_parts,
  table_main,
  table_pairs,
  table_probe_components,
  table_probe_models,
  table_replay,
  table_rho,
  table_saliency_parts,
  table_top_contact,
)

# fig_prediction waits for round two.
STEPS = (
  fig_learning_curves,
  fig_seeds,
  table_main,
  table_control,
  table_failure_modes,
  table_attribution,
  table_top_contact,
  table_error_tolerance,
  table_color_tests,
  table_camera_filter,
  table_replay,
  fig_real_rollouts,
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
  table_hinge_coverage,
  table_coverage,
  fig_chain_fits,
  fig_saliency_all,
  fig_saliency,
  fig_blur,
  fig_background,
  fig_foreground_split,
  fig_misalignment,
  fig_appearance,
  table_arm_cables,
  table_colors,
  predictors,
  table_rho,
)


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(description="Rebuild every figure and table from the CSVs.")
  for step in STEPS:
    step.main([])


if __name__ == "__main__":
  main()
