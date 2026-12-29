from __future__ import annotations

import mujoco
import onnxruntime
import torch
from torchvision.ops import nms

from vbrl.tasks import vbrl_task_ids


def main() -> None:
  major, minor = torch.cuda.get_device_capability()
  assert f"sm_{major}{minor}" in torch.cuda.get_arch_list()
  matrix = torch.randn(512, 512, device="cuda")
  matrix @ matrix
  matrix.half() @ matrix.half()
  with torch.autocast("cuda", torch.bfloat16):
    matrix @ matrix
  convolution = torch.nn.Conv2d(3, 32, 3).cuda()
  convolution(torch.randn(2, 3, 224, 224, device="cuda"))
  torch.linalg.inv(torch.randn(64, 64))
  nms(torch.rand(2, 4, device="cuda"), torch.rand(2, device="cuda"), 0.5)
  torch.cuda.synchronize()
  assert "CUDAExecutionProvider" in onnxruntime.get_available_providers()
  print(
    f"torch {torch.__version__} on {torch.cuda.get_device_name()}, "
    f"MuJoCo {mujoco.__version__}, ONNX Runtime {onnxruntime.__version__}, "
    f"{len(vbrl_task_ids())} tasks"
  )


if __name__ == "__main__":
  main()
