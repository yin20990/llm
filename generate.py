"""Continue a prompt with a trained Dense or MoE Transformer checkpoint."""

import argparse
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model.minimodel import minimodel


PROJECT_DIR = Path(__file__).resolve().parent


@torch.inference_mode()
def generate(model, tokens, seq_len, max_new_tokens, eos_id, temperature, top_k):
    for _ in range(max_new_tokens):
        context = tokens[:, -seq_len:]
        output = model(context)
        logits = output[0] if isinstance(output, tuple) else output
        logits = logits[:, -1, :]

        if temperature == 0:
            next_token = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k > 0:
                k = min(top_k, logits.size(-1))
                cutoff = logits.topk(k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            next_token = torch.multinomial(logits.softmax(dim=-1), num_samples=1)

        if next_token.item() == eos_id:
            break
        tokens = torch.cat((tokens, next_token), dim=1)
    return tokens[0].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_DIR / "checkpoints/dense.pt")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8, help="0 selects greedy decoding")
    parser.add_argument("--top-k", type=int, default=40, help="0 disables top-k filtering")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.max_new_tokens < 0 or args.top_k < 0:
        parser.error("--max-new-tokens and --top-k must be nonnegative")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")

    try:
        prompt = input("Prompt> ")
    except EOFError:
        parser.error("no prompt received on standard input")
    if not prompt.strip():
        parser.error("prompt must contain text")

    tokenizer = Tokenizer.from_file(str(PROJECT_DIR / "tokenizer/tokenizer.json"))
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not prompt_ids:
        parser.error("prompt did not produce any tokens")
    eos_id = tokenizer.token_to_id("<|im_end|>")
    if eos_id is None:
        raise ValueError("tokenizer is missing <|im_end|>")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    # Older Dense checkpoints predate the use_moe setting.
    model_config = {"use_moe": False, **checkpoint["model_config"]}
    if tokenizer.get_vocab_size() != model_config["vocab_size"]:
        raise ValueError("tokenizer vocabulary size differs from the checkpoint")
    device = torch.device(args.device)
    model = minimodel(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    torch.manual_seed(args.seed)
    tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output_ids = generate(
        model, tokens, checkpoint["seq_len"], args.max_new_tokens,
        eos_id, args.temperature, args.top_k,
    )
    print(tokenizer.decode(output_ids))


if __name__ == "__main__":
    main()
