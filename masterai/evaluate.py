from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import ModelConfig
from .data import PackedTokenDataset, load_token_stream
from .model import MasterAIModel
from .tokenizer import load_tokenizer


@torch.no_grad()
def evaluate(
    checkpoint_path: str,
    data_dir: str,
    batch_size: int = 2,
) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = ModelConfig(**checkpoint["model_config"])
    tokenizer = load_tokenizer(checkpoint_path.parent / "tokenizer.json")
    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match checkpoint")
    model = MasterAIModel(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    token_stream = load_token_stream(data_dir, tokenizer, max_tokens=5_000_000)
    dataset = PackedTokenDataset(
        token_stream, model.config.max_seq_len, pad_id=tokenizer.pad_id
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    total_tokens = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        _, loss = model(inputs, targets)
        valid_tokens = int(targets.ne(-100).sum().item())
        if loss is not None and valid_tokens:
            total_loss += float(loss.item()) * valid_tokens
            total_tokens += valid_tokens
    if total_tokens == 0:
        raise ValueError("Evaluation dataset has no valid target tokens")
    mean_loss = total_loss / total_tokens
    perplexity = math.exp(min(mean_loss, 80.0))
    return {
        "loss": mean_loss,
        "perplexity": perplexity,
        "tokens": float(total_tokens),
        "batches": float(len(loader)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained MASTERAI checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="Held-out UTF-8 evaluation corpus")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    print(evaluate(args.checkpoint, args.data, args.batch_size))


if __name__ == "__main__":
    main()
