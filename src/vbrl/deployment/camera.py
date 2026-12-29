from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pyrealsense2 as rs
import tyro

from vbrl.deployment.config import CROP, STILL, STREAM, STREAM_FPS, CameraCfg, load_task

STILL_RATES = (5, 15, 30)
TIMEOUT_MS = 8000


def open_stream(serial: str, width: int, height: int, fps: int) -> rs.pipeline:
  pipeline, stream = rs.pipeline(), rs.config()
  stream.enable_device(serial)
  stream.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
  pipeline.start(stream)
  return pipeline


def open_still_stream(serial: str) -> rs.pipeline:
  for fps in STILL_RATES:
    try:
      pipeline = open_stream(serial, *STILL, fps)
    except RuntimeError:
      continue
    if pipeline.try_wait_for_frames(TIMEOUT_MS)[0]:
      return pipeline
    pipeline.stop()
  raise RuntimeError(f"Camera {serial} delivers no frame at {STILL}.")


def color_sensor(pipeline: rs.pipeline) -> rs.sensor:
  for sensor in pipeline.get_active_profile().get_device().query_sensors():
    if any(p.stream_type() == rs.stream.color for p in sensor.get_stream_profiles()):
      return sensor
  raise RuntimeError("The camera has no color stream.")


def configure(pipeline: rs.pipeline, cfg: CameraCfg) -> None:
  sensor = color_sensor(pipeline)
  sensor.set_option(rs.option.enable_auto_exposure, 0)
  sensor.set_option(rs.option.exposure, cfg.exposure_us)
  sensor.set_option(rs.option.enable_auto_white_balance, 0)
  sensor.set_option(rs.option.white_balance, cfg.white_balance_k)
  sensor.set_option(rs.option.gain, cfg.gain)


def latest(pipeline: rs.pipeline, seconds: float) -> np.ndarray:
  deadline = time.monotonic() + seconds
  while True:
    frame = pipeline.wait_for_frames(TIMEOUT_MS).get_color_frame()
    if time.monotonic() > deadline:
      return np.array(frame.get_data())


def still(cfg: CameraCfg, *, seconds: float = 1.0) -> np.ndarray:
  pipeline = open_still_stream(cfg.serial)
  configure(pipeline, cfg)
  image = latest(pipeline, seconds)
  pipeline.stop()
  return image


def center_crop(image: np.ndarray, size: int = CROP) -> np.ndarray:
  top, left = (image.shape[0] - size) // 2, (image.shape[1] - size) // 2
  return image[top : top + size, left : left + size].copy()


class RealSenseCamera:
  def __init__(self, cfg: CameraCfg) -> None:
    self._pipeline = open_stream(cfg.serial, *STREAM, STREAM_FPS)
    self.sensor = color_sensor(self._pipeline)
    configure(self._pipeline, cfg)
    self._latest = self._read()
    self._stop = threading.Event()
    self._thread = threading.Thread(target=self._capture, daemon=True)
    self._thread.start()

  def _read(self) -> tuple[np.ndarray, float]:
    frame = self._pipeline.wait_for_frames(TIMEOUT_MS).get_color_frame()
    return center_crop(np.asanyarray(frame.get_data())), frame.get_timestamp()

  def _capture(self) -> None:
    while not self._stop.is_set():
      self._latest = self._read()

  def frame(self) -> tuple[np.ndarray, float]:
    image, stamp_ms = self._latest
    return image, time.time() * 1000.0 - stamp_ms

  def close(self) -> None:
    self._stop.set()
    self._thread.join(timeout=2.0)
    self._pipeline.stop()


def probe(task: tyro.conf.Positional[Path], exposures: tuple[float, ...] = ()) -> None:
  cfg = load_task(task)
  camera_cfg = cfg.rig.cameras[cfg.camera]
  camera = RealSenseCamera(camera_cfg)
  print(f"{'exposure':>8} {'median':>7} {'R/G':>6} {'clipped':>8}")
  for exposure in exposures or (camera_cfg.exposure_us,):
    camera.sensor.set_option(rs.option.exposure, exposure)
    time.sleep(2.0)
    image, _ = camera.frame()
    red, green = np.median(image[..., :2], axis=(0, 1))
    clipped = (image == 255).mean()
    print(f"{exposure:8.0f} {np.median(image):7.0f} {red / green:6.2f} {clipped:8.1%}")
  camera.close()


__all__ = ["RealSenseCamera", "center_crop", "still"]


if __name__ == "__main__":
  tyro.cli(probe)
