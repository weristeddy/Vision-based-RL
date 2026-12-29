from __future__ import annotations

from vbrl.scenes.presets import EVALUATION_SCENES, SCENES
from vbrl.tasks import vbrl_task_ids
from vbrl.vision.registry import ARCHITECTURES


def _print_section(title: str, rows: list[str]) -> None:
  print(f"{title} ({len(rows)})", *rows, sep="\n  ", end="\n\n")


def main() -> None:
  _print_section("Tasks", list(vbrl_task_ids()))
  _print_section(
    "Architectures",
    [f"{name:<26}{' + '.join(parts)}" for name, parts in ARCHITECTURES.items()],
  )
  _print_section(
    "Scenes",
    [
      f"{name:<26}{'evaluation' * (name in EVALUATION_SCENES)}".strip()
      for name in SCENES
    ],
  )


if __name__ == "__main__":
  main()
