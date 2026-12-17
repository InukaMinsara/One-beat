from __future__ import annotations

import argparse
import json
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
            with torch.autocast(
                device_type=device.type,
                dtype=dtype,
                enabled=device.type == "cuda",
            ):
                _, loss = model(inputs, targets)
            valid = int(targets.ne(-100).sum().item())
            if loss is not None and torch.isfinite(loss) and valid:
                total += float(loss.item()) * valid
                count += valid
    model.train(was_training)
    if count == 0:
        raise ValueError("SFT validation set contains no supervised target tokens")
    return total / count


def _save_sft_checkpoint(
    path: Path,
    *,
    epoch: int,
    step: int,
    model: MasterAIModel,
    optimizer: torch.optim.Optimizer,
    scaler,
    train_loss: float,
    validation_loss: float,
    best_validation_loss: float,
    base_checkpoint: str,
) -> None:
    payload = {
        "format_version": 3,
        "stage": "supervised_finetuning",
        "epoch": int(epoch),
        "step": int(step),
        "model_config": model.config.__dict__,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "train_loss": float(train_loss),
        "validation_loss": float(validation_loss),
        "best_validation_loss": float(best_validation_loss),
        "base_checkpoint": base_checkpoint,
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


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
    resume: str | Path | None = None,
) -> Path:
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")

    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_path = Path(checkpoint_path).expanduser().resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"Base checkpoint not found: {base_path}")
    base_checkpoint = torch.load(base_path, map_location=device, weights_only=False)
    model_config = ModelConfig(**base_checkpoint["model_config"])

    resume_checkpoint = None
    if resume:
        resume_path = Path(resume).expanduser().resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"SFT resume checkpoint not found: {resume_path}")
        resume_checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        if resume_checkpoint.get("stage") != "supervised_finetuning":
            raise ValueError("Resume file is not an SFT checkpoint.")
        resume_config = ModelConfig(**resume_checkpoint["model_config"])
        if resume_config != model_config:
            raise ValueError("SFT resume model config does not match the selected base model.")
        resume_tokenizer = resume_path.parent / "tokenizer.json"
        if not resume_tokenizer.is_file():
            raise FileNotFoundError(f"Tokenizer missing beside SFT resume checkpoint: {resume_tokenizer}")
        tokenizer_path = resume_tokenizer
    else:
        tokenizer_path = base_path.parent / "tokenizer.json"

    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Tokenizer missing beside checkpoint: {tokenizer_path}")
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError("Tokenizer vocabulary and checkpoint model configuration do not match.")

    dataset = InstructionDataset(
        dataset_path,
        tokenizer=tokenizer,
        max_seq_len=model_config.max_seq_len,
    )
    if len(dataset) < 2:
        raise ValueError("At least two valid SFT examples are required for train/validation split.")
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    val_count = max(1, int(len(indices) * validation_fraction))
    val_indices = indices[:val_count]
    train_indices = indices[val_count:]
    if not train_indices:
        raise ValueError("Not enough instruction examples after validation split.")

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
    model.load_state_dict(base_checkpoint["model_state"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.01
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and not use_bf16
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    output = Path(output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output / "tokenizer.json")
    base_copy = output / "base_checkpoint.pt"
    if not base_copy.exists():
        shutil.copy2(base_path, base_copy)

    start_epoch = 0
    global_step = 0
    best_val = float("inf")
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state"])
        if resume_checkpoint.get("optimizer_state"):
            optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
        if resume_checkpoint.get("scaler_state") and use_scaler:
            scaler.load_state_dict(resume_checkpoint["scaler_state"])
        start_epoch = int(resume_checkpoint.get("epoch", 0))
        global_step = int(resume_checkpoint.get("step", 0))
        best_val = float(resume_checkpoint.get("best_validation_loss", float("inf")))
        if resume_checkpoint.get("rng_state") is not None:
            torch.set_rng_state(resume_checkpoint["rng_state"].cpu())
        if torch.cuda.is_available() and resume_checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(resume_checkpoint["cuda_rng_state"])
    if start_epoch >= epochs:
        raise ValueError(
            f"Resume checkpoint already completed {start_epoch} epochs; requested epochs={epochs}."
        )

    final_path = output / "checkpoint_sft_final.pt"
    latest_path = output / "checkpoint_sft_latest.pt"
    metrics_path = output / "sft_metrics.jsonl"
    for epoch in range(start_epoch, epochs):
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
                raise RuntimeError("Non-finite SFT loss; training stopped safely.")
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
        best_val = min(best_val, val_loss)
        print(
            f"epoch={epoch + 1}/{epochs} train_loss={train_loss:.5f} "
            f"validation_loss={val_loss:.5f} best={best_val:.5f}"
        )
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "epoch": epoch + 1,
                "step": global_step,
                "train_loss": train_loss,
                "validation_loss": val_loss,
                "best_validation_loss": best_val,
            }) + "\n")
        _save_sft_checkpoint(
            latest_path, epoch=epoch + 1, step=global_step, model=model,
            optimizer=optimizer, scaler=scaler, train_loss=train_loss,
            validation_loss=val_loss, best_validation_loss=best_val,
            base_checkpoint=str(base_path),
        )
        if val_loss <= best_val:
            _save_sft_checkpoint(
                final_path, epoch=epoch + 1, step=global_step, model=model,
                optimizer=optimizer, scaler=scaler, train_loss=train_loss,
                validation_loss=val_loss, best_validation_loss=best_val,
                base_checkpoint=str(base_path),
            )

    print(f"Best SFT checkpoint: {final_path.resolve()} (validation_loss={best_val:.5f})")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Supervised fine-tune a MASTERAI checkpoint using reviewed instruction JSONL."
    )
    parser.add_argument("--checkpoint", required=True, help="Base pretraining checkpoint")
    parser.add_argument("--data", required=True, help="JSONL instruction dataset")
    parser.add_argument("--output", default="sft-checkpoints")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--resume", default=None, help="Resume from checkpoint_sft_latest.pt")
    args = parser.parse_args()
    fine_tune(
        args.checkpoint,
        args.data,
        args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        validation_fraction=args.validation_fraction,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
