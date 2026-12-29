"""Decoder-only Transformer with an optional sparse final feed-forward layer."""

import torch
from torch import nn

from model.ffn import SwiGLU
from model.moe import SparseMoE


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


def _apply_rope(xq, xk):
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

    def forward(self,x):
        b,seq_len,_ = x.shape
        xq,xk,xv=self.q_proj(x),self.k_proj(x),self.v_proj(x)
        xq = xq.view(b,seq_len,self.n_heads,self.head_dim).transpose(1,2)
        xk = xk.view(b,seq_len,self.n_kv_heads,self.head_dim).transpose(1,2)
        xv = xv.view(b,seq_len,self.n_kv_heads,self.head_dim).transpose(1,2)

        xq = self.q_norm(xq)
        xk = self.k_norm(xk)
        xq, xk = _apply_rope(xq, xk)

        repeats = self.n_heads // self.n_kv_heads
        xk = xk.repeat_interleave(repeats, dim=1)
        xv = xv.repeat_interleave(repeats, dim=1)
        scores = (xq @ xk.transpose(-2, -1)) / (self.head_dim ** 0.5)
        future = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool).triu(1)
        weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)

        out = (weights @ xv).transpose(1, 2).reshape(b, seq_len, self.d_model)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    """Run a pre-norm attention branch and a pre-norm feed-forward branch."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        ffn_dim: int,
        *,
        use_moe: bool = False,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, n_kv_heads)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SparseMoE(d_model, ffn_dim) if use_moe else SwiGLU(d_model, ffn_dim)

    def forward(
        self,
        x: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
        return_moe_stats: bool = False,
    ):
        x = x + self.attn(self.attn_norm(x))
        ffn_input = self.ffn_norm(x)
        if isinstance(self.ffn, SparseMoE):
            routed = self.ffn(
                ffn_input, token_mask=token_mask, return_aux_loss=return_moe_stats
            )
            if return_moe_stats:
                ffn_output, counts, aux_loss = routed
                return x + ffn_output, counts, aux_loss
            return x + routed[0]
        return x + self.ffn(ffn_input)


class TransformerLM(nn.Module):
    """Map token IDs [B, T] to next-token logits [B, T, vocab_size]."""

    def __init__(
        self,
        vocab_size: int = 6400,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        ffn_dim: int = 256,
        use_moe: bool = False,
    ) -> None:
        super().__init__()
        if use_moe and n_layers < 1:
            raise ValueError("MoE requires at least one Transformer block")
        self.use_moe = use_moe
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            TransformerBlock(
                d_model, n_heads, n_kv_heads, ffn_dim,
                use_moe=use_moe and layer_idx == n_layers - 1,
            )
            for layer_idx in range(n_layers)
        )
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # This matrix is also the output projection, so use a small initial scale.
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        self.lm_head.weight = self.token_embedding.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
        return_moe_stats: bool = False,
    ):
        if return_moe_stats and not self.use_moe:
            raise ValueError("Routing statistics require a MoE model")

        x = self.token_embedding(input_ids)
        for layer_idx, block in enumerate(self.blocks):
            if return_moe_stats and layer_idx == len(self.blocks) - 1:
                x, expert_counts, aux_loss = block(
                    x, token_mask=token_mask, return_moe_stats=True
                )
            else:
                x = block(x)

        logits = self.lm_head(self.norm(x))
        if return_moe_stats:
            return logits, expert_counts, aux_loss
        return logits
