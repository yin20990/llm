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
        self,
        x: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
        return_moe_stats: bool = False,
    ):
        x = x + self.attn(self.attn_norm(x))
        ffn_input = self.ffn_norm(x)
        if isinstance(self.ffn, MOEFeedForward):
            routed = self.ffn(
                ffn_input, token_mask=token_mask, return_aux_loss=return_moe_stats
            )
            if return_moe_stats:
                ffn_output, counts, aux_loss = routed
                return x + ffn_output, counts, aux_loss
            return x + routed[0]
        return x + self.ffn(ffn_input)


class LLM_test(nn.Module):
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
