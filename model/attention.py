"""Causal self-attention and rotary position embeddings."""

import torch
from torch import nn

class RMSNorm(nn.Module):
    """Normalize vectors along the last dimension using their RMS."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = x.to(torch.promote_types(x.dtype, torch.float32))
        mean_square = values.square().mean(dim=-1, keepdim=True)
        normalized = values * torch.rsqrt(mean_square + self.eps)
        return (normalized * self.weight).to(x.dtype)


def _apply_rope(xq: torch.Tensor, xk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate Q and K in [batch, heads, tokens, head_dim] layout."""
    seq_len, head_dim = xq.shape[-2:]
    positions = torch.arange(seq_len, device=xq.device, dtype=torch.float32)
    freq_indices = torch.arange(0, head_dim, 2, device=xq.device, dtype=torch.float32)
    inv_freq = 10_000.0 ** (-freq_indices / head_dim)
    angles = positions[:, None] * inv_freq[None, :]
    cos = angles.cos().to(xq.dtype)
    sin = angles.sin().to(xq.dtype)

    def rotate(x):
        first, second = x.chunk(2, dim=-1)
        return torch.cat(
            (first * cos - second * sin, first * sin + second * cos), dim=-1
        )

    return rotate(xq), rotate(xk)


class CausalSelfAttention(nn.Module):
    """Apply causal grouped-query attention with Q/K normalization and RoPE."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        if min(d_model, n_heads, n_kv_heads) <= 0:
            raise ValueError("d_model, n_heads, and n_kv_heads must be positive")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        if self.head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head_dim")
        self.n_kv_heads = n_kv_heads
        kv_dim = n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        query_shape = (batch_size, seq_len, self.n_heads, self.head_dim)
        kv_shape = (batch_size, seq_len, self.n_kv_heads, self.head_dim)
        xq = self.q_proj(x).view(query_shape).transpose(1, 2)
        xk = self.k_proj(x).view(kv_shape).transpose(1, 2)
        xv = self.v_proj(x).view(kv_shape).transpose(1, 2)

        xq = self.q_norm(xq)
        xk = self.k_norm(xk)
        xq, xk = _apply_rope(xq, xk)

        repeats = self.n_heads // self.n_kv_heads
        xk = xk.repeat_interleave(repeats, dim=1)
        xv = xv.repeat_interleave(repeats, dim=1)
        scores = (xq @ xk.transpose(-2, -1)) / (self.head_dim ** 0.5)
        future = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool).triu(1)
        weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)

        out = (weights @ xv).transpose(1, 2).reshape(batch_size, seq_len, self.d_model)
        return self.o_proj(out)
