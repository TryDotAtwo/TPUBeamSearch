"""Cube555 ResMLPQ inference with native PyTorch operators.

The Artgor trunk computes with BF16 parameters and activations. Linear
products return BF16 before the bias add, and LayerNorm follows the explicit
mean, centered variance, rsqrt, scale and shift expression (epsilon 1e-5).
The Q head reads BF16 operands, performs the dot and bias add in FP32, then
rounds to BF16 once. The result is widened to FP32 for score quantization by
the caller. The operation order matches the Artgor reference; different
accelerators and compiler reductions may still produce different keys.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


_STATE_SIZE = 150
_STORAGE_SIZE = 160
_MOVE_COUNT = 30
_EMBED_DIM = 24
_WIDTH = 1024
_RESIDUALS = 10
_CHECKPOINT_CONFIG = {
    "model_class": "ResMLPQ",
    "encoding": "embedding",
    "state_size": _STATE_SIZE,
    "num_classes": _STATE_SIZE,
    "output_dim": _MOVE_COUNT,
    "embed_dim": _EMBED_DIM,
    "d_model": _WIDTH,
    "num_res_blocks": _RESIDUALS,
}


class _BodyLinear(nn.Linear):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.mm(values, self.weight.T) + self.bias


class _BodyLayerNorm(nn.LayerNorm):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        centered = values - values.mean(dim=-1, keepdim=True)
        variance = centered.square().mean(dim=-1, keepdim=True)
        return centered * torch.rsqrt(variance + self.eps) * self.weight + self.bias


class _Residual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin1 = _BodyLinear(_WIDTH, _WIDTH, device="meta")
        self.ln1 = _BodyLayerNorm(_WIDTH, device="meta")
        self.lin2 = _BodyLinear(_WIDTH, _WIDTH, device="meta")
        self.ln2 = _BodyLayerNorm(_WIDTH, device="meta")

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.ln1(self.lin1(values)))
        return F.relu(values + self.ln2(self.lin2(hidden)))


class _Cube555Scorer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(_STATE_SIZE, _EMBED_DIM, device="meta")
        self.input_stack = nn.Sequential(
            _BodyLinear(_STATE_SIZE * _EMBED_DIM, _WIDTH, device="meta"),
            _BodyLayerNorm(_WIDTH, device="meta"),
            nn.ReLU(),
        )
        self.res_blocks = nn.ModuleList(_Residual() for _ in range(_RESIDUALS))
        self.q_head = nn.Linear(_WIDTH, _MOVE_COUNT, device="meta")

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        if (states.ndim != 2 or states.shape[1] not in (_STATE_SIZE, _STORAGE_SIZE)
                or states.dtype != torch.uint8):
            raise ValueError("Cube555 states must be uint8 [batch, 150 or 160]")
        labels = states[:, :_STATE_SIZE].to(torch.int32)
        hidden = self.input_stack(self.embedding(labels).flatten(1))
        for block in self.res_blocks:
            hidden = block(hidden)
        output = F.linear(hidden.float(), self.q_head.weight.float(), self.q_head.bias.float())
        return output.to(torch.bfloat16).float()


def load_cube555_scorer(checkpoint: str | Path, device: str | torch.device) -> nn.Module:
    """Load Artgor's 30-move Q checkpoint onto the requested PyTorch device.

    Pass ``"tpu"`` on a TorchTPU worker or ``"cpu"`` for a local numerical
    check. The input must be on the model device. This scorer uses the Q head
    only, slices the logical 150 state bytes and leaves score-to-key conversion
    to the search.
    """
    if str(device).split(":", 1)[0] == "tpu":
        try:
            import torch_tpu  # noqa: F401 - register the native TPU backend
        except ImportError as exc:
            raise RuntimeError("The tpu device requires the native torch_tpu package") from exc
    target = torch.device(device)
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = loaded.get("model_config", {})
    if any(config.get(name) != value for name, value in _CHECKPOINT_CONFIG.items()):
        raise ValueError("Expected the Cube555 ResMLPQ checkpoint with a 30-move Q head")
    weights = loaded.get("model", loaded.get("state_dict"))
    if weights is None:
        raise ValueError("The Cube555 checkpoint is missing its model weights")
    weights = {name.removeprefix("_orig_mod."): value for name, value in weights.items()}
    # The checkpoint's V head is auxiliary; one Q forward scores all moves.
    weights.pop("v_head.weight", None)
    weights.pop("v_head.bias", None)
    model = _Cube555Scorer()
    model.load_state_dict(weights, strict=True, assign=True)
    return model.requires_grad_(False).eval().to(device=target, dtype=torch.bfloat16)
