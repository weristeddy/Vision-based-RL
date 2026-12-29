from __future__ import annotations

import os
import select
import sys
import termios
import tty

import numpy as np

from vbrl.deployment.config import GOAL_RANGES

STEP = 0.02
MOVES = {"A": (2, STEP), "B": (2, -STEP), "C": (1, -STEP), "D": (1, STEP)}
LOW, HIGH = np.array(list(GOAL_RANGES["lift_cube"].values())).T


def move_goal(goal: np.ndarray, typed: str) -> np.ndarray:
  goal = goal.copy()
  for sequence in typed.replace("\x1bO", "\x1b[").split("\x1b[")[1:]:
    if sequence[:1] in MOVES:
      axis, step = MOVES[sequence[0]]
      goal[axis] = np.clip(round(goal[axis] + step, 6), LOW[axis], HIGH[axis])
  return goal


class ArrowKeys:
  def __enter__(self) -> ArrowKeys:
    self.active = sys.stdin.isatty()
    if self.active:
      self.original = termios.tcgetattr(sys.stdin)
      tty.setcbreak(sys.stdin)
    return self

  def __exit__(self, *exception: object) -> None:
    if self.active:
      termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.original)

  def read(self) -> str:
    if not self.active:
      return ""
    if termios.tcgetattr(sys.stdin)[3] & termios.ICANON:
      tty.setcbreak(sys.stdin, termios.TCSANOW)
    typed = b""
    while select.select([sys.stdin], [], [], 0)[0]:
      typed += os.read(sys.stdin.fileno(), 1024)
    return typed.decode("utf-8", "replace")


__all__ = ["ArrowKeys", "move_goal"]
