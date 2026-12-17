from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from .config import ModelConfig
from .instruction_data import InstructionDataset, make_sft_collate
from .model import MasterAIModel
from .tokenizer import load_tokenizer


def _run_eval(model, loader, device, dtype) -> float:
    was_training = model.training
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                _, loss = model(inputs, targets)
            valid = int(targets.ne(-100).sum().item())
            if loss is not None and valid:
                total += float(loss.item()) * valid
                count += valid
    model.train(was_training)
    if count == 0:
        raise ValueError("SFT validation set contains no supervised target tokens")
    return total / count


def fine_tune(
    checkpoint_path: str | Path,
    dataset_path: str | Path,
    output_dir: str | Path = "sft-checkpoints",
    *,
    epochs: int = 1,
    batch_size: int = 2,
    learning_rate: float = 5e-5,
    validation_fraction: float = 0.05,
    seed: int = 42,
    num_workers: int = 0,
) -> Path:
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")

    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = ModelConfig(**checkpoint["model_config"])
    tokenizer_path = checkpoint_path.parent / "tokenizer.json"
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError("Tokenizer vocabulary and checkpoint model configuration do not match")

    dataset = InstructionDataset(
        dataset_path,
        tokenizer=tokenizer,
        max_seq_len=model_config.max_seq_len,
    )
    if len(dataset) < 2:
        raise ValueError("At least two valid SFT examples are required for train/validation split")
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    val_count = max(1, int(len(indices) * validation_fraction))
    val_indices = indices[:val_count]
    train_indices = indices[val_count:]
    if not train_indices:
        raise ValueError("Not enough instruction examples after validation split")

    collate = make_sft_collate(tokenizer.pad_id)
    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    model = MasterAIModel(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.01
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and not use_bf16)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output / "tokenizer.json")
    shutil.copy2(checkpoint_path, output / "base_checkpoint.pt")

    best_val = float("inf")
    global_step = 0
    final_path = output / "checkpoint_sft_final.pt"
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        batches = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=dtype,
                enabled=device.type == "cuda",
            ):
                _, loss = model(inputs, targets)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("Non-finite SFT loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().item())
            batches += 1
            global_step += 1

        train_loss = total_loss / max(1, batches)
        val_loss = _run_eval(model, val_loader, device, dtype)
        print(
            f"epoch={epoch + 1}/{epochs} train_loss={train_loss:.5f} "
            f"validation_loss={val_loss:.5f}"
        )
        payload = {
            "format_version": 2,
            "stage": "supervised_finetuning",
            "epoch": epoch + 1,
            "step": global_step,
            "model_config": model_config.__dict__,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "base_checkpoint": str(checkpoint_path),
        }
        if val_loss < best_val:
            best_val = val_loss
            temporary = final_path.with_suffix(".tmp")
            torch.save(payload, temporary)
            temporary.replace(final_path)

    print(f"Best SFT checkpoint: {final_path.resolve()} (validation_loss={best_val:.5f})")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Supervised fine-tune a pretrained MASTERAI checkpoint on instruction JSONL"
    )
    parser.add_argument("--checkpoint", required=True, help="Base pretraining checkpoint")
    parser.add_argument("--data", required=True, help="JSONL instruction dataset")
    parser.add_argument("--output", default="sft-checkpoints")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    args = parser.parse_args()
    fine_tune(
        args.checkpoint,
        args.data,
        args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        validation_fraction=args.validation_fraction,
    )


if __name__ == "__main__":
    main()
