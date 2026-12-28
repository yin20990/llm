"""Train the Dense Transformer on the project's TinyStories data."""

import argparse
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from data import load_token_ids, make_batch
from model.transformer import TransformerLM


PROJECT_DIR = Path(__file__).resolve().parent


def sample_batch(ids, seq_len, batch_size, rng, device):
    starts = torch.randint(ids.numel() - seq_len, (batch_size,), generator=rng)
    x, y = make_batch(ids, starts.tolist(), seq_len)
    return x.to(device), y.to(device)


def next_token_loss(model, x, y):
    logits = model(x)
    # make_batch already shifts the targets by one token.
    return F.cross_entropy(logits.flatten(0, 1), y.flatten())


@torch.inference_mode()
def validation_loss(model, ids, args, device):
    was_training = model.training
    model.eval()
    # Use the same validation positions every time so losses are comparable.
    rng = torch.Generator().manual_seed(args.seed + 1)
    total = 0.0
    for _ in range(args.eval_batches):
        x, y = sample_batch(ids, args.seq_len, args.batch_size, rng, device)
        total += next_token_loss(model, x, y).item()
    model.train(was_training)
    return total / args.eval_batches


def save_checkpoint(path, model, model_config, seq_len, step, val_loss):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary_path = Path(stream.name)
        try:
            torch.save(
                {
                    "model_config": model_config,
                    "model_state_dict": model.state_dict(),
                    "seq_len": seq_len,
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
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_DIR / "checkpoints/dense.pt")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.seq_len, args.eval_every, args.eval_batches) <= 0:
        parser.error("steps, batch size, sequence length and evaluation settings must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    train_rng = torch.Generator().manual_seed(args.seed)

    tokenizer = Tokenizer.from_file(str(PROJECT_DIR / "tokenizer/tokenizer.json"))
    train_ids = load_token_ids(PROJECT_DIR / "datasets/tinystories_train.jsonl", tokenizer)
    val_ids = load_token_ids(PROJECT_DIR / "datasets/tinystories_validation.jsonl", tokenizer)
    if min(train_ids.numel(), val_ids.numel()) <= args.seq_len:
        parser.error("both datasets must contain at least seq_len + 1 tokens")

    model_config = {
        "vocab_size": tokenizer.get_vocab_size(),
        "d_model": 128,
        "n_layers": 4,
        "n_heads": 4,
        "n_kv_heads": 2,
        "ffn_dim": 256,
    }
    model = TransformerLM(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"device={device} | train tokens={train_ids.numel():,} | val tokens={val_ids.numel():,}")
    print(f"step 0 | val loss {validation_loss(model, val_ids, args, device):.4f}")

    best_val_loss = math.inf
    best_step = 0
    total_train_loss = 0.0
    steps_since_eval = 0
    model.train()
    for step in range(1, args.steps + 1):
        x, y = sample_batch(train_ids, args.seq_len, args.batch_size, train_rng, device)
        optimizer.zero_grad(set_to_none=True)
        loss = next_token_loss(model, x, y)
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise RuntimeError(f"non-finite training loss at step {step}")
        loss.backward()
        optimizer.step()
        total_train_loss += loss_value
        steps_since_eval += 1

        if step % args.eval_every == 0 or step == args.steps:
            train_loss = total_train_loss / steps_since_eval
            val_loss = validation_loss(model, val_ids, args, device)
            if not math.isfinite(val_loss):
                raise RuntimeError(f"non-finite validation loss at step {step}")
            if val_loss < best_val_loss:
                save_checkpoint(args.checkpoint, model, model_config, args.seq_len, step, val_loss)
                best_val_loss = val_loss
                best_step = step
            print(f"step {step} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")
            total_train_loss = 0.0
            steps_since_eval = 0

    print(f"best checkpoint: {args.checkpoint} | step {best_step} | val loss {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
