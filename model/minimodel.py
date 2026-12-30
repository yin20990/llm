"""Decoder blocks and the decoder-only language model."""

import torch
from torch import nn

from .attention import CausalSelfAttention, RMSNorm
from .config import TransformerConfig
from .ffn import FeedForward, MOEFeedForward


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
        self.ffn = MOEFeedForward(d_model, ffn_dim) if use_moe else FeedForward(d_model, ffn_dim)

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.attn_norm(x))
        ffn_input = self.ffn_norm(x)
        if isinstance(self.ffn, MOEFeedForward):
            ffn_output, expert_ids, routing_probs = self.ffn(ffn_input)
            return x + ffn_output, expert_ids, routing_probs
        return x + self.ffn(ffn_input)


class minimodel(nn.Module):
    """Map token IDs [B, T] to next-token logits [B, T, vocab_size]."""

    def __init__(
        self,
        vocab_size: int = TransformerConfig.vocab_size,
        d_model: int = TransformerConfig.d_model,
        n_layers: int = TransformerConfig.n_layers,
        n_heads: int = TransformerConfig.n_heads,
        n_kv_heads: int = TransformerConfig.n_kv_heads,
        ffn_dim: int = TransformerConfig.ffn_dim,
        use_moe: bool = TransformerConfig.use_moe,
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
        self, input_ids: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return logits and, for MoE, Top-K expert IDs and routing probabilities."""
        x = self.token_embedding(input_ids)
        for layer_idx, block in enumerate(self.blocks):
            if self.use_moe and layer_idx == len(self.blocks) - 1:
                x, expert_ids, routing_probs = block(x)
            else:
                x = block(x)

        logits = self.lm_head(self.norm(x))
        if self.use_moe:
            return logits, expert_ids, routing_probs
        return logits
