"""Dense decoder-only Transformer for next-token prediction."""

import torch
from torch import nn
from torch.nn import functional as F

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
    def __init__(self,d_model,n_heads,n_kv_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model//n_heads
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


class TransformerBlock(nn.Module):
    """Run a pre-norm attention branch and a pre-norm feed-forward branch."""

    def __init__(
        self, d_model: int, n_heads: int, n_kv_heads: int, ffn_dim: int
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, n_kv_heads)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.ffn(self.ffn_norm(x))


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
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            TransformerBlock(d_model, n_heads, n_kv_heads, ffn_dim)
            for _ in range(n_layers)
        )
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # This matrix is also the output projection, so use a small initial scale.
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.norm(x))
