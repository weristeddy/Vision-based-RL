from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
import tyro
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from vbrl.asset_zoo.robots import WXAI
from vbrl.deployment.config import STILL, STREAM, load_rig
from vbrl.rig.measure import read_image, write_image
from vbrl.rig.view import (
  CALIBRATION_FILE,
  camera_matrix,
  pose_from_mujoco,
  pose_to_mujoco,
  transform,
)

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
BOARD = cv2.aruco.CharucoBoard((5, 7), 0.055, 0.041, DICTIONARY)
BOARD_THICKNESS_M = 0.005
MIN_CORNERS = 12
MARKER_ID = 41
MARKER_POINTS = 0.0175 * np.array(
  [[-1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, -1.0, 0.0]]
)
MOVE_SECONDS = 4.0
EXPOSURE_SECONDS = 3.0
HOME = np.array([WXAI.home_joint_pos[joint] for joint in WXAI.arm_joints])

BOARD_VIEWS = (
  (+0.00, +0.00, +0.00, +0.00, +0.00, +0.00),
  (-0.23, -0.35, -0.09, -0.20, +0.04, +0.01),
  (-0.13, -0.34, +0.29, -0.22, -0.07, +0.05),
  (+0.18, -0.34, +0.32, -0.19, +0.32, -0.19),
  (+0.13, -0.26, -0.01, -0.07, +0.16, -0.60),
  (-0.09, -0.08, -0.18, +0.26, +0.07, -0.54),
  (+0.23, -0.32, -0.34, +0.35, +0.29, -0.57),
  (+0.02, -0.32, -0.21, -0.08, -0.25, -0.49),
  (-0.24, -0.08, +0.31, -0.09, -0.04, -0.51),
  (-0.11, +0.23, +0.12, -0.16, -0.21, -0.58),
  (-0.08, +0.32, +0.35, -0.07, +0.12, -0.57),
  (-0.25, +0.17, -0.15, +0.22, -0.31, -0.24),
  (+0.14, -0.30, -0.32, +0.29, -0.29, +0.21),
  (+0.21, -0.06, -0.33, +0.23, +0.12, +0.16),
  (+0.02, -0.35, -0.33, +0.04, +0.33, +0.52),
  (+0.25, -0.22, +0.13, -0.03, +0.19, +0.59),
  (+0.21, +0.24, +0.27, -0.18, +0.24, +0.57),
  (-0.16, +0.26, +0.34, -0.10, -0.35, +0.32),
  (-0.12, -0.08, -0.09, +0.15, -0.24, +0.55),
  (-0.07, -0.33, +0.26, -0.07, -0.32, +0.60),
)

MARKER_VIEWS = (
  (-0.07, +0.28, -0.18, -0.10, -0.02, +0.10),
  (-0.60, +0.51, +0.07, +0.18, +0.02, -0.57),
  (-0.34, +0.69, +0.22, +0.78, -0.04, -0.52),
  (-0.13, +0.52, -0.04, +0.96, -0.32, -0.49),
  (+0.24, +0.69, +0.09, +0.98, -0.04, -0.43),
  (+0.28, +0.66, -0.06, +0.77, +0.55, -0.33),
  (-0.13, +0.46, -0.21, +0.69, +0.10, -0.82),
  (-0.44, -0.03, -0.66, +0.59, -0.13, -1.05),
  (-0.11, -0.12, -0.77, +0.49, -0.73, -0.95),
  (-0.14, +0.37, -0.13, +0.29, -0.74, -0.96),
  (+0.22, +0.63, -0.15, +0.89, -0.70, -0.27),
  (+0.48, +0.20, -0.44, +0.65, -0.33, -0.09),
  (-0.05, +0.15, -0.56, +0.85, -0.40, +0.56),
  (-0.38, +0.40, -0.35, +0.93, +0.04, +0.17),
  (-0.07, +0.53, -0.01, +0.81, +0.58, +0.64),
  (+0.09, +0.50, -0.09, +1.00, +0.22, +1.07),
  (+0.35, +0.36, -0.22, +0.75, -0.07, +1.11),
  (+0.56, +0.10, -0.52, +0.45, +0.14, +1.12),
  (+0.15, +0.41, -0.42, +0.92, +0.66, +1.11),
  (-0.07, -0.14, -0.80, +0.74, +0.73, +0.79),
)


@dataclass(frozen=True)
class View:
  camera_parent: np.ndarray
  target_parent: np.ndarray
  points: np.ndarray
  pixels: np.ndarray


def capture(folder: Path) -> None:
  import pyrealsense2 as rs

  from vbrl.deployment.arm import REST_POSE, TrossenArm
  from vbrl.deployment.camera import color_sensor, latest, open_still_stream

  rig = load_rig()

  def open_camera(name: str) -> rs.pipeline:
    pipeline = open_still_stream(rig.cameras[name].serial)
    color_sensor(pipeline).set_option(rs.option.enable_auto_exposure, 1)
    modes = {}
    for profile in color_sensor(pipeline).get_stream_profiles():
      if profile.stream_type() == rs.stream.color:
        values = profile.as_video_stream_profile().get_intrinsics()
        if (values.width, values.height) in (STREAM, STILL):
          modes[f"{values.width}x{values.height}"] = {
            "fx": values.fx,
            "fy": values.fy,
            "cx": values.ppx,
            "cy": values.ppy,
            "distortion": values.coeffs,
          }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}_intrinsics.json").write_text(json.dumps(modes))
    return pipeline

  def photograph(name: str, camera: rs.pipeline, views: tuple, gripper: float) -> None:
    joints = []
    for index, delta in enumerate(views):
      arm.move_to((*(HOME + delta), gripper), seconds=MOVE_SECONDS)
      time.sleep(0.4)
      write_image(folder / f"{name}_{index:02d}.png", latest(camera, EXPOSURE_SECONDS))
      joints.append(arm.read()[0].tolist())
      print(f"{name} {index + 1} of {len(views)}")
    (folder / f"{name}_joints.json").write_text(json.dumps(joints))

  arm = TrossenArm(rig.arm_ip)
  wrist, external = open_camera("wrist"), open_camera("external")
  try:
    input("Lay the ChArUco board on the table in view of both cameras, then Enter.")
    arm.lift(seconds=MOVE_SECONDS)
    photograph("board", wrist, BOARD_VIEWS, WXAI.home_joint_pos[WXAI.gripper_joint])
    arm.lift(seconds=MOVE_SECONDS)
    arm.move_to(REST_POSE, seconds=MOVE_SECONDS)
    write_image(folder / "table.png", latest(external, EXPOSURE_SECONDS))
    arm.lift(seconds=MOVE_SECONDS)
    input("Remove the board and put the marker on the closed gripper, then Enter.")
    photograph("marker", external, MARKER_VIEWS, arm.read()[0][-1])
    arm.lift(seconds=MOVE_SECONDS)
    input("Take the marker off, then Enter to park the arm.")
  finally:
    wrist.stop()
    external.stop()
    arm.park(seconds=MOVE_SECONDS)
    arm.close()


def wrist_link_poses(folder: Path, name: str) -> list[np.ndarray]:
  model = mujoco.MjModel.from_xml_path(str(WXAI.xml))
  data = mujoco.MjData(model)
  link = data.body(WXAI.gripper_body)
  poses = []
  for joints in json.loads((folder / f"{name}_joints.json").read_text()):
    data.qpos[:6] = joints[:6]
    mujoco.mj_kinematics(model, data)
    poses.append(transform(link.xmat.reshape(3, 3), link.xpos))
  return poses


def detect_board(image: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
  gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
  corners, ids, _, _ = cv2.aruco.CharucoDetector(BOARD).detectBoard(gray)
  if ids is None or len(ids) < MIN_CORNERS:
    return None
  points, pixels = BOARD.matchImagePoints(corners, ids)
  return points.reshape(-1, 3), pixels.reshape(-1, 2)


def detect_marker(image: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
  gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
  corners, ids, _ = cv2.aruco.ArucoDetector(DICTIONARY).detectMarkers(gray)
  if ids is None or MARKER_ID not in ids:
    return None
  return MARKER_POINTS, corners[ids.ravel().tolist().index(MARKER_ID)][0]


def target_in_camera(
  points: np.ndarray, pixels: np.ndarray, optics: tuple
) -> np.ndarray:
  square = len(points) == len(MARKER_POINTS)
  flag = cv2.SOLVEPNP_IPPE_SQUARE if square else cv2.SOLVEPNP_SQPNP
  _, rotation, position = cv2.solvePnP(points, pixels, *optics, flags=flag)
  rotation, position = cv2.solvePnPRefineLM(points, pixels, *optics, rotation, position)
  return transform(cv2.Rodrigues(rotation)[0], position.ravel())


def fit(
  views: list[View], optics: tuple, camera: np.ndarray
) -> tuple[np.ndarray, float]:
  first = views[0]
  seen = target_in_camera(first.points, first.pixels, optics)
  target = np.linalg.inv(first.target_parent) @ first.camera_parent @ camera @ seen

  def pack(pose: np.ndarray) -> np.ndarray:
    return np.r_[Rotation.from_matrix(pose[:3, :3]).as_rotvec(), pose[:3, 3]]

  def unpack(vector: np.ndarray) -> np.ndarray:
    return transform(Rotation.from_rotvec(vector[:3]).as_matrix(), vector[3:])

  def errors(parameters: np.ndarray) -> np.ndarray:
    camera, target = unpack(parameters[:6]), unpack(parameters[6:])
    residuals = []
    for view in views:
      in_camera = (
        np.linalg.inv(view.camera_parent @ camera) @ view.target_parent @ target
      )
      rotation = cv2.Rodrigues(in_camera[:3, :3])[0]
      projected, _ = cv2.projectPoints(view.points, rotation, in_camera[:3, 3], *optics)
      residuals.append((projected.reshape(-1, 2) - view.pixels).ravel())
    return np.concatenate(residuals)

  solution = least_squares(errors, np.r_[pack(camera), pack(target)])
  return unpack(solution.x[:6]), float(np.sqrt(np.mean(solution.fun**2)))


def solve(folder: Path) -> dict[str, Any]:
  calibration = json.loads(CALIBRATION_FILE.read_text())
  poses = {}
  for name, target, detect in (
    ("wrist", "board", detect_board),
    ("external", "marker", detect_marker),
  ):
    camera = calibration["cameras"][name]
    camera["intrinsics"] = json.loads((folder / f"{name}_intrinsics.json").read_text())
    optics = camera_matrix(camera["intrinsics"]["{}x{}".format(*STILL)])
    views = []
    for index, link in enumerate(wrist_link_poses(folder, target)):
      seen = detect(read_image(folder / f"{target}_{index:02d}.png"))
      if seen:
        parents = (link, np.eye(4)) if name == "wrist" else (np.eye(4), link)
        views.append(View(*parents, *seen))
    guess = pose_from_mujoco(camera["pos"], camera["quat"])
    poses[name], camera["rms_px"] = fit(views, optics, guess)
    camera["pos"], camera["quat"] = pose_to_mujoco(poses[name])
    moved = np.linalg.norm(poses[name][:3, 3] - guess[:3, 3]) * 1000.0
    print(
      f"{name}: {len(views)} views, {camera['rms_px']:.2f} px, moved {moved:.1f} mm\n"
      f'  <camera name="{WXAI.cameras[name]}" '
      f'pos="{" ".join(map(str, camera["pos"]))}" '
      f'quat="{" ".join(map(str, camera["quat"]))}"'
    )

  points, pixels = detect_board(read_image(folder / "table.png"))
  board = poses["external"] @ target_in_camera(points, pixels, optics)
  x, y, z = board[:3, :3] @ points.T + board[:3, 3:]
  plane = np.linalg.lstsq(np.c_[np.ones_like(x), x, y], z, rcond=None)[0]
  plane[0] -= BOARD_THICKNESS_M
  calibration["table_plane"] = plane.round(6).tolist()
  print(f"table: z = {plane[0]:+.4f} {plane[1]:+.4f} x {plane[2]:+.4f} y")
  return calibration


def calibrate(
  folder: Path = Path("artifacts/calibration"), solve_only: bool = False
) -> None:
  if not solve_only:
    capture(folder)
  text = json.dumps(solve(folder), indent=2)
  text = re.sub(r"\[[^\[\]]+\]", lambda m: " ".join(m.group().split()), text)
  CALIBRATION_FILE.write_text(text + "\n")
  print(f"Wrote {CALIBRATION_FILE}; paste both camera poses into {WXAI.xml.name}.")


if __name__ == "__main__":
  tyro.cli(calibrate)
