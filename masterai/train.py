from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import AppConfig, ModelConfig
from .data import PackedTokenDataset, load_token_stream
from .model import MasterAIModel
from .tokenizer import BPETokenizer, ByteTokenizer, load_tokenizer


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


def _autocast_context(device: torch.device, dtype: torch.dtype):
    return torch.autocast(
        device_type=device.type,
        dtype=dtype,
        enabled=device.type == "cuda",
    )


@torch.no_grad()
def estimate_loss(model, loader, device, autocast_dtype, batches: int) -> float:
    was_training = model.training
    model.eval()
    losses: list[float] = []
    try:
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
            with _autocast_context(device, autocast_dtype):
                _, loss = model(x, y)
            if loss is not None and torch.isfinite(loss):
                losses.append(float(loss.item()))
    finally:
        model.train(was_training)
    if not losses:
        raise ValueError("Validation loader yielded no valid batches")
    return sum(losses) / len(losses)


def save_checkpoint(
    path: Path,
    model: MasterAIModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    app_config: AppConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 2,
        "stage": "pretraining",
        "step": step,
        "model_config": model.config.__dict__,
        "app_config": app_config.to_dict(),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _resolve_tokenizer(
    data_dir: str | Path,
    output_path: Path,
    resume: str | Path | None,
    train_cfg,
    exclude_paths=None,
):
    candidates: list[Path] = []
    if resume:
        candidates.append(Path(resume).expanduser().resolve().parent / "tokenizer.json")
    candidates.append(output_path / "tokenizer.json")
    for candidate in candidates:
        if candidate.is_file():
            return load_tokenizer(candidate)

    return BPETokenizer.train_from_directory(
        data_dir,
        vocab_size=train_cfg.tokenizer_vocab_size,
        max_training_bytes=train_cfg.tokenizer_max_bytes,
        exclude_paths=exclude_paths or (),
    )


def train(
    data_dir: str | Path,
    output_dir: str | Path = "checkpoints",
    config_path: str | Path = "configs/t4.json",
    resume: str | Path | None = None,
    exclude_paths=None,
) -> Path:
    app_config = AppConfig.load(config_path)
    train_cfg = app_config.training
    set_seed(train_cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    tokenizer = _resolve_tokenizer(data_dir, output_path, resume, train_cfg, exclude_paths)
    app_config.model.vocab_size = int(tokenizer.vocab_size)

    resume_checkpoint = None
    if resume:
        resume_checkpoint = torch.load(resume, map_location=device, weights_only=False)
        saved_model_config = ModelConfig(**resume_checkpoint["model_config"])
        if saved_model_config.vocab_size != tokenizer.vocab_size:
            raise ValueError(
                "Resume checkpoint and tokenizer vocabulary do not match. "
                "Use the tokenizer.json saved beside that checkpoint."
            )
        app_config.model = saved_model_config
    app_config.model.validate()
    tokenizer.save(output_path / "tokenizer.json")

    token_stream = load_token_stream(
        data_dir,
        tokenizer,
        max_tokens=train_cfg.max_tokens,
        exclude_paths=exclude_paths or (),
    )
    sequence_length = app_config.model.max_seq_len
    if token_stream.numel() < (2 * sequence_length + 4):
        raise ValueError(
            f"Corpus has {token_stream.numel()} tokens; at least "
            f"{2 * sequence_length + 4} are required for a non-overlapping "
            "training and validation split. Add more data or reduce max_seq_len."
        )
    sequence_length = app_config.model.max_seq_len
    if token_stream.numel() < (2 * sequence_length + 4):
        raise ValueError(
            f"Corpus has {token_stream.numel()} tokens; at least "
            f"{2 * sequence_length + 4} are required for a non-overlapping "
            "training and validation split. Add more data or reduce max_seq_len."
        )
    split_at = max(
        sequence_length + 2,
        min(
            int(token_stream.numel() * 0.90),
            token_stream.numel() - sequence_length - 2,
        ),
    )
    train_tokens = token_stream[:split_at]
    val_tokens = token_stream[split_at:]
    train_dataset = PackedTokenDataset(
        train_tokens, app_config.model.max_seq_len, pad_id=tokenizer.pad_id
    )
    val_dataset = PackedTokenDataset(
        val_tokens, app_config.model.max_seq_len, pad_id=tokenizer.pad_id
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        num_workers=train_cfg.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    model = MasterAIModel(app_config.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=train_cfg.weight_decay,
    )
    start_step = 0
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state"])
        if "optimizer_state" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
        start_step = int(resume_checkpoint.get("step", 0))
        if resume_checkpoint.get("rng_state") is not None:
            torch.set_rng_state(resume_checkpoint["rng_state"].cpu())
        if torch.cuda.is_available() and resume_checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(resume_checkpoint["cuda_rng_state"])

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and not use_bf16
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    app_config.save(output_path / "training_config.json")
    loader_iter = iter(train_loader)
    progress = tqdm(range(start_step, train_cfg.max_steps), desc="MASTERAI pretraining")
    for step in progress:
        learning_rate = learning_rate_at(step, train_cfg)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0

        for _ in range(train_cfg.grad_accum_steps):
            try:
                x, y = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                x, y = next(loader_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with _autocast_context(device, autocast_dtype):
                _, loss = model(x, y)
                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError("Non-finite or missing training loss")
                scaled_loss = loss / train_cfg.grad_accum_steps
            scaler.scale(scaled_loss).backward()
            accumulated_loss += float(loss.detach().item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        progress.set_postfix(
            loss=f"{accumulated_loss / train_cfg.grad_accum_steps:.4f}",
            lr=f"{learning_rate:.2e}",
        )

        if (step + 1) % train_cfg.eval_interval == 0:
            val_loss = estimate_loss(
                model, val_loader, device, autocast_dtype, train_cfg.eval_batches
            )
            progress.write(f"step={step + 1} validation_loss={val_loss:.4f}")
            save_checkpoint(
                output_path / "checkpoint_latest.pt", model, optimizer, step + 1, app_config
            )

        if (step + 1) % train_cfg.save_interval == 0:
            save_checkpoint(
                output_path / f"checkpoint_step_{step + 1}.pt",
                model,
                optimizer,
                step + 1,
                app_config,
            )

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
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Path inside the corpus root to exclude (repeat for multiple files)",
    )
    args = parser.parse_args()
    train(args.data, args.output, args.config, args.resume, exclude_paths=args.exclude)


if __name__ == "__main__":
    main()
