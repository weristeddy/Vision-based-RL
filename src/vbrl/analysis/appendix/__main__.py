from __future__ import annotations

import argparse
from typing import Any

PARTS = (
  "hyper",
  "observations",
  "randomization",
  "architectures",
  "e2e",
  "dinov3",
  "layout",
)


def main(argv: Any = None) -> None:
  import importlib

  parser = argparse.ArgumentParser(description="Appendix tables and figures.")
  parser.add_argument("--part", choices=PARTS, action="append")
  for part in parser.parse_args(argv).part or PARTS:
    module = importlib.import_module(f"vbrl.analysis.appendix.{part}")
    for path in module.build():
      print(path)


if __name__ == "__main__":
  main()
