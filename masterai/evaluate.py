from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import ModelConfig
from .data import PackedTokenDataset, load_token_stream
from .model import MasterAIModel
from .tokenizer import ByteTokenizer


@torch.no_grad()
def evaluate(checkpoint_path: str, data_dir: str, batch_size: int = 4) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = MasterAIModel(ModelConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    token_stream = load_token_stream(data_dir, ByteTokenizer(), max_tokens=5_000_000)
    dataset = PackedTokenDataset(token_stream, model.config.max_seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    batches = 0
    for x, y in loader:
        _, loss = model(x.to(device), y.to(device))
        if loss is not None:
            total_loss += float(loss.item())
            batches += 1
    mean_loss = total_loss / max(1, batches)
    try:
        perplexity = math.exp(min(mean_loss, 80.0))
    except OverflowError:
        perplexity = float("inf")
    return {"loss": mean_loss, "perplexity": perplexity, "batches": float(batches)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained MASTERAI checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    print(evaluate(args.checkpoint, args.data, args.batch_size))


if __name__ == "__main__":
    main()
