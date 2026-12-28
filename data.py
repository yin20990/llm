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


if __name__ == "__main__":
    ids = torch.tensor([10, 20, 30, 40, 50, 60], dtype=torch.long)
    x, y = make_batch(ids, starts=[0, 2], seq_len=3)

    assert torch.equal(x, torch.tensor([[10, 20, 30], [30, 40, 50]]))
    assert torch.equal(y, torch.tensor([[20, 30, 40], [40, 50, 60]]))
    assert torch.equal(y[:, :-1], x[:, 1:])
    print(f"固定输入：x={x.tolist()}，y={y.tolist()}")

    project_dir = Path(__file__).resolve().parent
    tokenizer = Tokenizer.from_file(str(project_dir / "tokenizer" / "tokenizer.json"))
    train_ids = load_token_ids(project_dir / "datasets" / "tinystories_train.jsonl", tokenizer)
    validation_ids = load_token_ids(
        project_dir / "datasets" / "tinystories_validation.jsonl", tokenizer
    )
    print(f"词表：{tokenizer.get_vocab_size():,} 个 token")
    print(f"训练集：{train_ids.numel():,} 个 token")
    print(f"验证集：{validation_ids.numel():,} 个 token")

    x, y = make_batch(train_ids, starts=[0, 64], seq_len=64)
    assert x.shape == y.shape == (2, 64)
    assert torch.equal(y[:, :-1], x[:, 1:])
    print(f"真实语料 batch：x={list(x.shape)}，y={list(y.shape)}")
    print(f"第一条输入的前 8 个 ID：{x[0, :8].tolist()}")
    print(f"第一条标签的前 8 个 ID：{y[0, :8].tolist()}")
    print("第 1 步通过")
