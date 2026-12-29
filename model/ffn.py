"""SwiGLU feed-forward layer shared by Dense blocks and MoE experts."""

import torch
from torch import nn
from torch.nn import functional as F


class SwiGLU(nn.Module):
    """Gate an expanded representation before projecting it back."""

    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(x))
        return self.down_proj(gate * self.up_proj(x))
