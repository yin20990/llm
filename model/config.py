"""Architecture defaults for the decoder-only language model."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TransformerConfig:
    """Model settings stored as a dictionary in training checkpoints."""

    vocab_size: int = 6400
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    ffn_dim: int = 256
    use_moe: bool = True
