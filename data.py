import json
from pathlib import Path
import torch
from tokenizers import Tokenizer


def load_token_ids(path: str | Path, tokenizer: Tokenizer) -> torch.Tensor:
    """读取 JSONL 的 text 字段，把各篇文档编码成一条 token ID 序列。"""
    eos_id = tokenizer.token_to_id("<|im_end|>")
    if eos_id is None:
        raise ValueError("MiniMind tokenizer 缺少结束标记 <|im_end|>")

    ids = []
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            text = json.loads(line)["text"]
            ids.extend(tokenizer.encode(text, add_special_tokens=False).ids)
            ids.append(eos_id)

    return torch.tensor(ids, dtype=torch.long)


def make_batch(
    ids: torch.Tensor,
    starts: list[int],
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """从一维 token ID 序列构造形状为 [B, T] 的输入和标签。"""
    if ids.ndim != 1:
        raise ValueError("ids 必须是一维张量")
    if seq_len <= 0 or not starts:
        raise ValueError("seq_len 必须为正数，starts 至少包含一个起点")
    if min(starts) < 0 or max(starts) + seq_len >= ids.numel():
        raise ValueError("每个起点后必须有 seq_len + 1 个 token")

    x = torch.stack([ids[start : start + seq_len] for start in starts])
    y = torch.stack([ids[start + 1 : start + seq_len + 1] for start in starts])
    return x, y
