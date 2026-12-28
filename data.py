import torch


def make_batch(
    ids: torch.Tensor,
    starts: list[int],
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """从一维 token ID 序列构造形状为 [B, T] 的输入和标签。"""
    # TODO: 从每个 start 取 seq_len 个 token 作为输入。
    # TODO: 从 start + 1 取 seq_len 个 token 作为标签。
    # TODO: 分别用 torch.stack 把输入和标签拼成两个批次。
    raise NotImplementedError("先完成 make_batch")


if __name__ == "__main__":
    ids = torch.tensor([10, 20, 30, 40, 50, 60], dtype=torch.long)
    x, y = make_batch(ids, starts=[0, 2], seq_len=3)

    assert torch.equal(x, torch.tensor([[10, 20, 30], [30, 40, 50]]))
    assert torch.equal(y, torch.tensor([[20, 30, 40], [40, 50, 60]]))
    assert torch.equal(y[:, :-1], x[:, 1:])

    print("第 1 步通过")
