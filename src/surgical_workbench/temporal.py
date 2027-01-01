"""Positional pooling and action-balanced retrieval supervision for the V2 pilot."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class TemporalTransformer(nn.Module):
    """Learn a residual over the frozen frame mean. Inputs are [windows, time, dim]."""

    def __init__(self, dim: int, window_frames: int, *, width: int, heads: int,
                 layers: int, feedforward: int, dropout: float):
        super().__init__()
        self.project = nn.Linear(dim, width)
        self.position = nn.Parameter(torch.empty(window_frames, width))
        nn.init.normal_(self.position, std=0.02)
        block = nn.TransformerEncoderLayer(
            width, heads, feedforward, dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.residual = nn.Linear(width, dim, bias=False)
        nn.init.zeros_(self.residual.weight)

    def forward(self, frames: Tensor) -> Tensor:
        if frames.ndim != 3 or frames.shape[1:] != (self.position.size(0), self.project.in_features):
            raise ValueError("Expected [windows, configured frame count, embedding dimension]")
        tokens = self.project(frames) + self.position
        correction = self.residual(self.encoder(tokens).mean(dim=1))
        return F.normalize(frames.mean(dim=1) + correction, dim=-1)


def multi_positive_loss(scores: Tensor, positives: Tensor, temperature: float) -> Tensor:
    """Average over positive windows per action, then equally over actions."""
    if scores.ndim != 2 or not scores.numel() or positives.shape != scores.shape:
        raise ValueError("Expected matching nonempty [actions, windows] scores and masks")
    if positives.dtype != torch.bool or not positives.any(dim=1).all():
        raise ValueError("Each boolean action row needs at least one positive")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    log_probs = F.log_softmax(scores / temperature, dim=1)
    per_action = -(log_probs * positives).sum(dim=1) / positives.sum(dim=1)
    return per_action.mean()
