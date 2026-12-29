"""A sparse feed-forward layer with four experts and two routes per token."""

import torch
from torch import nn

from model.ffn import SwiGLU


class SparseMoE(nn.Module):
    num_experts = 4
    top_k = 2

    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.router = nn.Linear(d_model, self.num_experts, bias=False)
        self.experts = nn.ModuleList(
            SwiGLU(d_model, ffn_dim) for _ in range(self.num_experts)
        )

    def route(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the normalized weights and expert IDs for each flat token."""
        weights, expert_ids, _ = self._route(tokens)
        return weights, expert_ids

    def _route(self, tokens: torch.Tensor):
        logits = self.router(tokens)
        routing_dtype = torch.promote_types(logits.dtype, torch.float32)
        probabilities = logits.softmax(dim=-1, dtype=routing_dtype)
        weights, expert_ids = probabilities.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights, expert_ids, probabilities

    def forward(
        self,
        x: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
        return_aux_loss: bool = False,
    ):
        """Return mixed activations, expert counts, and optionally the balancing loss."""
        if x.ndim != 3:
            raise ValueError("SparseMoE expects an input of shape [B, T, D]")

        tokens = x.flatten(0, 1)
        weights, expert_ids, probabilities = self._route(tokens)
        mixed = torch.zeros_like(tokens)
        for expert_id, expert in enumerate(self.experts):
            token_ids, slots = torch.where(expert_ids == expert_id)
            if token_ids.numel() == 0:
                continue
            expert_output = expert(tokens[token_ids])
            expert_weights = weights[token_ids, slots].unsqueeze(-1)
            weighted_output = expert_output * expert_weights
            mixed.index_add_(0, token_ids, weighted_output.to(mixed.dtype))

        if token_mask is not None:
            if token_mask.shape != x.shape[:2] or token_mask.dtype != torch.bool:
                raise ValueError("token_mask must be boolean with shape [B, T]")
            valid = token_mask.flatten()
            expert_ids = expert_ids[valid]
            probabilities = probabilities[valid]

        expert_counts = torch.bincount(
            expert_ids.flatten(), minlength=self.num_experts
        )
        output = mixed.reshape_as(x)
        if not return_aux_loss:
            return output, expert_counts

        # Divide by all Top-K assignments so the expert fractions sum to one.
        fractions = expert_counts.to(probabilities.dtype) / max(expert_ids.numel(), 1)
        mean_probs = probabilities.sum(dim=0) / max(probabilities.size(0), 1)
        aux_loss = self.num_experts * (fractions * mean_probs).sum()
        return output, expert_counts, aux_loss
