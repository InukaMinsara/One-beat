from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from .config import AppConfig
from .data import PackedTokenDataset, load_token_stream
from .model import MasterAIModel
from .tokenizer import ByteTokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def learning_rate_at(step: int, config) -> float:
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(1, config.warmup_steps)
    progress = (step - config.warmup_steps) / max(1, config.max_steps - config.warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_learning_rate + cosine * (
        config.learning_rate - config.min_learning_rate
    )


@torch.no_grad()
def estimate_loss(model, loader, device, autocast_dtype, batches: int) -> float:
    model.eval()
    losses: list[float] = []
    iterator = iter(loader)
    for _ in range(max(1, batches)):
        try:
            x, y = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            try:
                x, y = next(iterator)
            except StopIteration:
                break
        x, y = x.to(device), y.to(device)
        enabled = device.type == "cuda"
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=enabled):
            _, loss = model(x, y)
        if loss is not None and torch.isfinite(loss):
            losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def save_checkpoint(path: Path, model, optimizer, step: int, app_config: AppConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model_config": app_config.model.__dict__,
        "app_config": app_config.to_dict(),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(
    data_dir: str | Path,
    output_dir: str | Path = "checkpoints",
    config_path: str | Path = "configs/t4.json",
    resume: str | Path | None = None,
) -> Path:
    app_config = AppConfig.load(config_path)
    train_cfg = app_config.training
    set_seed(train_cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = ByteTokenizer()
    token_stream = load_token_stream(data_dir, tokenizer, max_tokens=train_cfg.max_tokens)
    split_at = max(app_config.model.max_seq_len + 2, int(token_stream.numel() * 0.98))
    split_at = min(split_at, token_stream.numel() - 2)
    train_tokens = token_stream[:split_at]
    val_tokens = token_stream[split_at - app_config.model.max_seq_len :]
    train_dataset = PackedTokenDataset(train_tokens, app_config.model.max_seq_len)
    val_dataset = PackedTokenDataset(val_tokens, app_config.model.max_seq_len)

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        num_workers=train_cfg.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    if len(train_loader) == 0:
        raise ValueError("Not enough training tokens for one full batch")

    model = MasterAIModel(app_config.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=train_cfg.weight_decay,
    )
    start_step = 0
    if resume:
        checkpoint = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_step = int(checkpoint.get("step", 0))

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and not use_bf16)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    app_config.save(output_path / "training_config.json")
    tokenizer.save(str(output_path / "tokenizer.json"))

    loader_iter = iter(train_loader)
    progress = tqdm(range(start_step, train_cfg.max_steps), desc="MASTERAI training")
    for step in progress:
        lr = learning_rate_at(step, train_cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0

        for _ in range(train_cfg.grad_accum_steps):
            try:
                x, y = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                x, y = next(loader_iter)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=use_amp,
            ):
                _, loss = model(x, y)
                if loss is None:
                    raise RuntimeError("Model did not return a training loss")
                scaled_loss = loss / train_cfg.grad_accum_steps
            scaler.scale(scaled_loss).backward()
            accumulated_loss += float(loss.detach().item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        progress.set_postfix(loss=f"{accumulated_loss / train_cfg.grad_accum_steps:.4f}", lr=f"{lr:.2e}")

        if (step + 1) % train_cfg.eval_interval == 0:
            val_loss = estimate_loss(
                model, val_loader, device, autocast_dtype, train_cfg.eval_batches
            )
            progress.write(f"step={step + 1} validation_loss={val_loss:.4f}")
            save_checkpoint(output_path / "checkpoint_latest.pt", model, optimizer, step + 1, app_config)

        if (step + 1) % train_cfg.save_interval == 0:
            save_checkpoint(output_path / f"checkpoint_step_{step + 1}.pt", model, optimizer, step + 1, app_config)

    final_path = output_path / "checkpoint_final.pt"
    save_checkpoint(final_path, model, optimizer, train_cfg.max_steps, app_config)
    print(f"Training complete. Checkpoint: {final_path.resolve()}")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MASTERAI from scratch")
    parser.add_argument("--data", required=True, help="Directory containing UTF-8 text/code files")
    parser.add_argument("--output", default="checkpoints")
    parser.add_argument("--config", default="configs/t4.json")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    train(args.data, args.output, args.config, args.resume)


if __name__ == "__main__":
    main()
