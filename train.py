"""Train the Dense or final-block MoE Transformer on TinyStories."""

import argparse
import math
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from data import load_token_ids
from model.config import TransformerConfig
from model.transformer import LLM_test


PROJECT_DIR = Path(__file__).resolve().parent
IGNORE_INDEX = -100


class TokenWindowDataset(Dataset):
    """Return adjacent input and target slices for one token window."""

    def __init__(self, ids: torch.Tensor, seq_len: int) -> None:
        self.ids = ids
        self.seq_len = seq_len
        self.num_targets = ids.numel() - 1

    def __len__(self) -> int:
        return (self.num_targets + self.seq_len - 1) // self.seq_len

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        start = index * self.seq_len
        end = min(start + self.seq_len, self.num_targets)
        return self.ids[start:end], self.ids[start + 1 : end + 1]


def collate_windows(windows):
    """Right-pad inputs and mark padded targets for cross-entropy to ignore."""
    inputs, targets = zip(*windows)
    return (
        pad_sequence(inputs, batch_first=True, padding_value=0),
        pad_sequence(targets, batch_first=True, padding_value=IGNORE_INDEX),
    )


def token_cross_entropy(logits, y, valid=None):
    # The dataset already shifts the targets by one token.
    if valid is None:
        valid = y.ne(IGNORE_INDEX)
    return F.cross_entropy(logits[valid], y[valid])


def moe_load_balancing_loss(expert_ids, routing_probs, valid):
    """Compute the router loss and expert counts over valid target positions."""
    expert_ids = expert_ids[valid]
    routing_probs = routing_probs[valid]
    num_experts = routing_probs.size(-1)
    counts = torch.bincount(expert_ids.flatten(), minlength=num_experts)

    # Each valid token contributes Top-K assignments and one probability vector.
    fractions = counts.to(routing_probs.dtype) / max(expert_ids.numel(), 1)
    mean_probs = routing_probs.sum(dim=0) / max(routing_probs.size(0), 1)
    return num_experts * (fractions * mean_probs).sum(), counts


@torch.inference_mode()
def validation_loss(model, loader, device):
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_targets = 0
    for x, y in loader:
        valid = y.ne(IGNORE_INDEX)
        batch_targets = valid.sum().item()
        x, y, valid = x.to(device), y.to(device), valid.to(device)
        output = model(x)
        logits = output[0] if model.use_moe else output
        total_loss += token_cross_entropy(logits, y, valid).item() * batch_targets
        total_targets += batch_targets
    model.train(was_training)
    return total_loss / total_targets


def save_checkpoint(path, model, model_config, seq_len, epoch, step, val_loss):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary_path = Path(stream.name)
        try:
            torch.save(
                {
                    "model_config": model_config,
                    "model_state_dict": model.state_dict(),
                    "seq_len": seq_len,
                    "epoch": epoch,
                    "step": step,
                    "val_loss": val_loss,
                },
                stream,
            )
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--moe", action="store_true", help="use MoE in the final block")
    parser.add_argument("--moe-aux-weight", type=float, default=0.01)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.seq_len) <= 0:
        parser.error("epochs, batch size and sequence length must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if not math.isfinite(args.moe_aux_weight) or args.moe_aux_weight < 0:
        parser.error("--moe-aux-weight must be finite and nonnegative")
    if args.checkpoint is None:
        filename = "moe.pt" if args.moe else "dense.pt"
        args.checkpoint = PROJECT_DIR / "checkpoints" / filename

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    train_rng = torch.Generator().manual_seed(args.seed)

    tokenizer = Tokenizer.from_file(str(PROJECT_DIR / "tokenizer/tokenizer.json"))
    train_ids = load_token_ids(PROJECT_DIR / "datasets/tinystories_train.jsonl", tokenizer)
    val_ids = load_token_ids(PROJECT_DIR / "datasets/tinystories_validation.jsonl", tokenizer)
    if min(train_ids.numel(), val_ids.numel()) < 2:
        parser.error("both datasets must contain at least two tokens")

    train_loader = DataLoader(
        TokenWindowDataset(train_ids, args.seq_len),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        generator=train_rng,
        collate_fn=collate_windows,
    )
    val_loader = DataLoader(
        TokenWindowDataset(val_ids, args.seq_len),
        batch_size=args.batch_size,
        drop_last=False,
        collate_fn=collate_windows,
    )

    model_config = asdict(
        TransformerConfig(vocab_size=tokenizer.get_vocab_size(), use_moe=args.moe)
    )
    model = LLM_test(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"device={device} | train tokens={train_ids.numel():,} | val tokens={val_ids.numel():,}")
    print(f"epoch 0 | step 0 | val loss {validation_loss(model, val_loader, device):.4f}")

    best_val_loss = math.inf
    best_epoch = 0
    step = 0
    model.train()
    for epoch in range(1, args.epochs + 1):
        total_train_loss = 0.0
        total_aux_loss = 0.0
        epoch_expert_counts = None
        train_targets = 0
        for x, y in train_loader:
            valid = y.ne(IGNORE_INDEX)
            batch_targets = valid.sum().item()
            x, y, valid = x.to(device), y.to(device), valid.to(device)
            step += 1
            optimizer.zero_grad(set_to_none=True)
            output = model(x)
            if args.moe:
                logits, expert_ids, routing_probs = output
                lm_loss = token_cross_entropy(logits, y, valid)
                aux_loss, counts = moe_load_balancing_loss(expert_ids, routing_probs, valid)
                loss = lm_loss + args.moe_aux_weight * aux_loss
                total_aux_loss += aux_loss.item() * batch_targets
                epoch_expert_counts = (
                    counts if epoch_expert_counts is None else epoch_expert_counts + counts
                )
            else:
                logits = output
                lm_loss = loss = token_cross_entropy(logits, y, valid)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise RuntimeError(f"non-finite training loss at epoch {epoch}, step {step}")
            loss.backward()
            optimizer.step()

            total_train_loss += (lm_loss.item() if args.moe else loss_value) * batch_targets
            train_targets += batch_targets

        train_loss = total_train_loss / train_targets
        val_loss = validation_loss(model, val_loader, device)
        if not math.isfinite(val_loss):
            raise RuntimeError(f"non-finite validation loss at epoch {epoch}")
        if val_loss < best_val_loss:
            save_checkpoint(args.checkpoint, model, model_config, args.seq_len, epoch, step, val_loss)
            best_val_loss = val_loss
            best_epoch = epoch
        print(
            f"epoch {epoch}/{args.epochs} | step {step} | train targets {train_targets:,} | "
            f"train loss {train_loss:.4f} | val loss {val_loss:.4f}"
        )
        if epoch_expert_counts is not None:
            print(
                f"  aux loss {total_aux_loss / train_targets:.4f} | "
                f"expert assignments {epoch_expert_counts.tolist()}"
            )

    print(f"best checkpoint: {args.checkpoint} | epoch {best_epoch} | val loss {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
