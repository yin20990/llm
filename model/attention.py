import torch
from torch import nn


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
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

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
