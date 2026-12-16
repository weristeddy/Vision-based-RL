from __future__ import annotations

from typing import Any

from vbrl.analysis.appendix.common import latex_table, number, variant_name, write

AFA_VARIANTS = (
  "DinoV2ViTS14-AfaFull6",
  "R3MResNet50-AfaFull32",
  "R3MResNet50L3-AfaFull16",
)
SIZE = (224, 224)
PREPROCESS = {
  "to_unit_interval": "uint8 to [0, 1], no resize",
  "preprocess_dinov2": "[0, 1], bilinear resize, ImageNet mean and std",
  "preprocess_dinov3": "[0, 1], bicubic resize, ImageNet mean and std",
  "preprocess_r3m": "[0, 1], bilinear resize, times 255 (R3M normalizes inside)",
}


def _encoder(variant: str) -> Any:
  from vbrl.vision.architectures import ARCHITECTURES
  from vbrl.vision.registry import build_encoder

  return build_encoder(ARCHITECTURES[variant], input_dim=SIZE).to("cuda:0")


def _blocks() -> tuple:
  import torch.nn as nn

  from vbrl.vision.backbones.scratch import CompactViTBlock

  return (CompactViTBlock, nn.MultiheadAttention)


def _shape(output: Any) -> tuple:
  first = output[0] if isinstance(output, tuple) else output
  return tuple(first.shape[1:])


def trace(module: Any, run: Any, prefix: str) -> list[dict]:
  # Leaf modules (a ViT block counts as one) in call order: output shape and
  # parameters, and every module's own parameters (tokens, embeddings) as a row.
  blocks = _blocks()
  leaves = []
  for name, m in module.named_modules():
    inside = any(name.startswith(p + ".") for p, _ in leaves)
    if inside:
      continue
    if not list(m.children()) or isinstance(m, blocks):
      leaves.append((name, m))
  calls, handles = [], []
  for name, m in leaves:
    handles.append(
      m.register_forward_hook(
        lambda mod, i, o, name=name: calls.append((name, mod, _shape(o)))
      )
    )
  run()
  for h in handles:
    h.remove()
  rows = []
  for name, m in module.named_modules():
    own = sum(p.numel() for p in m.parameters(recurse=False))
    if own and not (not list(m.children()) or isinstance(m, blocks)):
      shapes = [tuple(p.shape) for p in m.parameters(recurse=False)]
      rows.append(
        {
          "layer": f"{prefix}{name or 'tokens'}: "
          + ", ".join(n for n, _ in m.named_parameters(recurse=False)),
          "kind": "parameters",
          "shape": shapes,
          "params": own,
        }
      )
  called = {name for name, _, _ in calls}
  for name, m in leaves:
    if name not in called and any(p.numel() for p in m.parameters()):
      rows.append(
        {
          "layer": f"{prefix}{name}",
          "kind": _kind(m) + ", not called",
          "shape": (),
          "params": sum(p.numel() for p in m.parameters()),
        }
      )
  seen = set()
  for name, m, shape in calls:
    if name in seen:
      continue
    seen.add(name)
    rows.append(
      {
        "layer": f"{prefix}{name}",
        "kind": _kind(m),
        "shape": shape,
        "params": sum(p.numel() for p in m.parameters()),
      }
    )
  return rows


def _kind(m: Any) -> str:
  import torch.nn as nn

  if isinstance(m, nn.Conv2d):
    return (
      f"Conv {m.kernel_size[0]}$\\times${m.kernel_size[1]}, stride {m.stride[0]}, "
      f"{m.in_channels}$\\to${m.out_channels}"
    )
  if isinstance(m, nn.Linear):
    return f"Linear {m.in_features}$\\to${m.out_features}"
  if isinstance(m, nn.LayerNorm):
    return f"LayerNorm {m.normalized_shape[0]}"
  if isinstance(m, nn.MultiheadAttention):
    return f"Attention, {m.num_heads} heads"
  name = type(m).__name__
  if name == "CompactViTBlock":
    attention = m.attn
    return (
      f"Transformer block, {attention.num_heads} heads, width {attention.embed_dim}"
    )
  return name


def _forward(encoder: Any) -> Any:
  import torch

  images = torch.zeros(1, 3, *SIZE, dtype=torch.uint8, device="cuda:0")

  def run() -> None:
    with torch.no_grad():
      encoder(images)

  return run


def _fmt(shape: Any) -> str:
  if isinstance(shape, list):
    return "; ".join(_fmt(s) for s in shape)
  return r"$\times$".join(str(s) for s in shape) if shape else "--"


def _input_shape(module: Any, run: Any) -> tuple:
  captured = []

  def hook(_m: Any, args: Any) -> None:
    captured.append(tuple(args[0].shape[1:]))

  handle = module.register_forward_pre_hook(hook)
  run()
  handle.remove()
  return captured[0]


def layer_table(variant: str, name: str, label: str, caption: str) -> str:
  encoder = _encoder(variant)
  rows = trace(encoder.backbone, _forward(encoder), "backbone.")
  extract = getattr(encoder, "extract", None)
  rows.append(
    {
      "layer": "readout",
      "kind": getattr(extract, "__name__", "features").replace("_", " "),
      "shape": _input_shape(encoder.adapter, _forward(encoder)),
      "params": 0,
    }
  )
  rows += [
    r
    for r in trace(encoder.adapter, _forward(encoder), "head.")
    if not r["layer"].startswith("head.tokens")
  ]
  total = sum(p.numel() for p in encoder.parameters())
  trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
  table = [
    [
      r["layer"].replace("_", r"\_"),
      r["kind"],
      _fmt(r["shape"]),
      number(r["params"]) if r["params"] else "--",
    ]
    for r in rows
  ]
  table.append(["Total", "", f"{encoder.output_dim}", number(total)])
  text = latex_table(
    "llll",
    ["Layer", "Type", "Output shape", "Parameters"],
    table,
    caption + f" Trainable: {number(trainable)} of {number(total)} parameters.",
    label,
    rules=(len(table) - 1,),
  )
  return write(name, text)


def afa_table() -> Any:
  columns = []
  for variant in AFA_VARIANTS:
    encoder = _encoder(variant)
    rows = trace(encoder.adapter, _forward(encoder), "")
    shape = _input_shape(encoder.adapter, _forward(encoder))
    columns.append((variant, shape, rows, encoder))
  layers = list(dict.fromkeys(r["layer"] for _, _, rows, _ in columns for r in rows))
  header = ["Layer", "Type"]
  for variant, *_ in columns:
    header += [f"{variant_name(variant)}: shape", "params"]
  table = [
    ["input (encoder features)", ""]
    + sum(([_fmt(i), "--"] for _, i, _, _ in columns), [])
  ]
  for layer in layers:
    kinds = {
      next((r["kind"] for r in rows if r["layer"] == layer), "")
      for _, _, rows, _ in columns
    }
    unused = all("not called" in k for k in kinds)
    kind = kinds.pop() if len(kinds) == 1 else min(kinds).split(" ")[0]
    if unused and "not called" not in kind:
      kind += ", not called"
    row = [layer.replace("_", r"\_"), kind]
    for _, _, rows, _ in columns:
      found = next((r for r in rows if r["layer"] == layer), None)
      row += (
        ["--", "--"]
        if found is None
        else [
          _fmt(found["shape"]),
          number(found["params"]) if found["params"] else "--",
        ]
      )
    table.append(row)
  totals = ["Total adapter", ""]
  for _, _, _, encoder in columns:
    totals += [
      str(encoder.output_dim),
      number(sum(p.numel() for p in encoder.adapter.parameters())),
    ]
  table.append(totals)
  caption = (
    "The AFA adapter per encoder, traced on a 224$\\times$224 image: one learned "
    "latent query attends over the encoder's feature map (the patch tokens of "
    "DINOv2's last block, R3M's last or third ResNet stage), with as many 64-"
    "dimensional heads as the encoder has channels / 64, at the encoder's full "
    "width (no projection); queries and keys are normalized per head; a LayerNorm "
    "follows. 0.pool: latent, the query token; 0.pool.norm is part of the module but not called in its forward pass. Output shape without the batch."
  )
  return write(
    "table_arch_afa",
    latex_table(
      "ll" + "rr" * len(columns),
      header,
      table,
      caption,
      "tab:arch-afa",
      rules=(1, len(table) - 1),
    ),
  )


def preprocessing() -> list[list[str]]:
  import torch

  from vbrl.vision.registry import ENCODERS

  rows = []
  for name, spec in ENCODERS.items():
    out = spec.preprocess(torch.zeros(1, 3, *SIZE, dtype=torch.uint8))
    rows.append(
      [
        name.replace("_", r"\_"),
        PREPROCESS[spec.preprocess.__name__],
        _fmt(tuple(out.shape[1:])),
        spec.weights,
        "yes" if spec.trainable else "no (frozen)",
      ]
    )
  return rows


def build() -> list:
  written = [
    layer_table(
      "NatureCnn-FlattenRelu",
      "table_arch_cnn",
      "tab:arch-cnn",
      "Scratch CNN: the Nature CNN trunk with ManiSkill3's flatten readout (the "
      "feature map flattened, a linear layer to 256 and a ReLU), traced on a "
      "224$\\times$224 image; output shape without the batch.",
    ),
    layer_table(
      "CompactVit-Svea",
      "table_arch_vit",
      "tab:arch-vit",
      "Scratch ViT: a compact ViT (16-pixel patches, CLS token, learned position "
      "embedding) whose CLS token after the final LayerNorm passes SVEA's head "
      "(linear layer to 256, LayerNorm, Tanh), traced on a 224$\\times$224 image; "
      "output shape without the batch.",
    ),
    afa_table(),
  ]
  caption = (
    "Image preprocessing per encoder, from the registry's preprocessing functions, "
    "applied to a 224$\\times$224 camera image: the operations and the shape the "
    "backbone receives."
  )
  text = latex_table(
    "lllll",
    ["Encoder", "Preprocessing", "Input shape", "Weights", "Trained"],
    preprocessing(),
    caption,
    "tab:preprocessing",
  )
  written.append(write("table_preprocessing", text))
  return written


__all__ = ["build", "trace"]
