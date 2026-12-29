from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from vbrl.deployment.config import CROP, STILL, STREAM
from vbrl.paths import REPO_ROOT

CALIBRATION_FILE = REPO_ROOT / "configs/deployment/calibration.json"
CV_TO_MUJOCO = np.diag([1.0, -1.0, -1.0])


def transform(rotation: np.ndarray, position: np.ndarray) -> np.ndarray:
  pose = np.eye(4)
  pose[:3, :3], pose[:3, 3] = rotation, position
  return pose


def pose_from_mujoco(pos: Any, quat: Any) -> np.ndarray:
  rotation = Rotation.from_quat(quat, scalar_first=True).as_matrix()
  return transform(rotation @ CV_TO_MUJOCO, pos)


def pose_to_mujoco(pose: np.ndarray) -> tuple[list[float], list[float]]:
  rotation = Rotation.from_matrix(pose[:3, :3] @ CV_TO_MUJOCO)
  quat = rotation.as_quat(scalar_first=True, canonical=True)
  return pose[:3, 3].round(6).tolist(), quat.round(6).tolist()


def camera_matrix(intrinsics: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
  fx, fy, cx, cy = (intrinsics[name] for name in ("fx", "fy", "cx", "cy"))
  matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
  return matrix, np.array(intrinsics["distortion"])


@dataclass(frozen=True)
class ExternalView:
  matrix: np.ndarray
  distortion: np.ndarray
  pose: np.ndarray
  table: tuple[float, float, float]
  size: tuple[int, int]

  @classmethod
  def load(cls, size: tuple[int, int] = STILL) -> ExternalView:
    calibration = json.loads(CALIBRATION_FILE.read_text())
    camera = calibration["cameras"]["external"]
    matrix, distortion = camera_matrix(camera["intrinsics"]["{}x{}".format(*size)])
    pose = pose_from_mujoco(camera["pos"], camera["quat"])
    return cls(matrix, distortion, pose, tuple(calibration["table_plane"]), size)

  @classmethod
  def for_image(cls, image: np.ndarray) -> ExternalView:
    height, width = image.shape[:2]
    if (width, height) != (CROP, CROP):
      return cls.load((width, height))
    view = cls.load(STREAM)
    matrix = view.matrix.copy()
    matrix[:2, 2] -= (np.array(view.size) - CROP) // 2
    return replace(view, matrix=matrix, size=(CROP, CROP))

  def project(self, points: np.ndarray) -> np.ndarray:
    in_camera = np.linalg.inv(self.pose)
    pixels, _ = cv2.projectPoints(
      points,
      cv2.Rodrigues(in_camera[:3, :3])[0],
      in_camera[:3, 3],
      self.matrix,
      self.distortion,
    )
    return pixels.reshape(-1, 2)

  def above_table(self, xy: np.ndarray, height: float) -> np.ndarray:
    offset, slope_x, slope_y = self.table
    return np.c_[xy, offset + xy @ (slope_x, slope_y) + height]

  def on_table(self, pixel: Any, height: float = 0.0) -> np.ndarray:
    point = np.array(pixel, dtype=float).reshape(1, 1, 2)
    ray = np.append(cv2.undistortPoints(point, self.matrix, self.distortion), 1.0)
    ray, origin = self.pose[:3, :3] @ ray, self.pose[:3, 3]
    offset, slope_x, slope_y = self.table
    normal = np.array((-slope_x, -slope_y, 1.0))
    distance = (offset + height - normal @ origin) / (normal @ ray)
    return (origin + distance * ray)[:2]


__all__ = [
  "CALIBRATION_FILE",
  "ExternalView",
  "camera_matrix",
  "pose_from_mujoco",
  "pose_to_mujoco",
  "transform",
]
