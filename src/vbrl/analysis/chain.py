from __future__ import annotations

from typing import Any


def keypoints(links: Any) -> Any:
  # Both ends and every hinge: chain_landmarks lists end, centre, hinge, ..., end.
  from vbrl.tasks.push_chain.geometry import chain_landmarks

  count = links.shape[-2]
  return chain_landmarks(links)[..., [0, *range(2, 2 * count, 2), 2 * count], :]


def keypoint_error(links: Any, goal: Any) -> Any:
  # Mean distance of the keypoints to the goal's, in the better of the two
  # end-to-end orderings: the chain is symmetric.
  import torch

  current, target = keypoints(links), keypoints(goal)
  forward = torch.linalg.vector_norm(current - target, dim=-1).mean(-1)
  backward = torch.linalg.vector_norm(current - target.flip(-2), dim=-1).mean(-1)
  return torch.minimum(forward, backward)


def pose_keypoint_error(pose: Any, goal: Any) -> float:
  # A measured chain pose (x, y, centre yaw, hinges) against the goal's.
  import torch

  from vbrl.rig.measure import links

  return float(
    keypoint_error(
      torch.tensor(links(pose), dtype=torch.float64),
      torch.tensor(links(goal), dtype=torch.float64),
    )
  )


__all__ = ["keypoint_error", "keypoints", "pose_keypoint_error"]
