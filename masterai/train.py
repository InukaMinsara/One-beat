from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import AppConfig, ModelConfig
from .data import PackedTokenDataset, load_token_stream
from .model import MasterAIModel
from .tokenizer import BPETokenizer, load_tokenizer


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
    weighted_loss = 0.0
    valid_tokens = 0
    try:
        iterator = iter(loader)
        for _ in range(max(1, batches)):
            try:
                inputs, targets = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                try:
                    inputs, targets = next(iterator)
                except StopIteration:
                    break
            inputs, targets = inputs.to(device), targets.to(device)
            with _autocast_context(device, autocast_dtype):
                _, loss = model(inputs, targets)
            count = int(targets.ne(-100).sum().item())
            if loss is not None and torch.isfinite(loss) and count:
                weighted_loss += float(loss.item()) * count
                valid_tokens += count
    finally:
        model.train(was_training)
    if valid_tokens == 0:
        raise ValueError("Validation loader yielded no valid target tokens")
    return weighted_loss / valid_tokens


def save_checkpoint(
    path: Path,
    model: MasterAIModel,
    optimizer: torch.optim.Optimizer,
    scaler,
    step: int,
    app_config: AppConfig,
    best_validation_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 3,
        "stage": "pretraining",
        "step": int(step),
        "model_config": model.config.__dict__,
        "app_config": app_config.to_dict(),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "best_validation_loss": float(best_validation_loss),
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
    exclude_paths: Iterable[str | Path] = (),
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
        exclude_paths=exclude_paths,
    )


def _make_loader(tokens, seq_len, pad_id, batch_size, *, shuffle, workers, pin_memory):
    dataset = PackedTokenDataset(tokens, seq_len, pad_id=pad_id)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def train(
    data_dir: str | Path,
    output_dir: str | Path = "checkpoints",
    config_path: str | Path = "configs/t4.json",
    resume: str | Path | None = None,
    exclude_paths: Iterable[str | Path] = (),
    *,
    validation_data_dir: str | Path | None = None,
    max_steps: int | None = None,
    max_tokens: int | None = None,
) -> Path:
    app_config = AppConfig.load(config_path)
    train_cfg = app_config.training
    exclusions = list(exclude_paths)
    if validation_data_dir is not None:
        exclusions.append(validation_data_dir)
    if max_steps is not None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        train_cfg.max_steps = int(max_steps)
    if max_tokens is not None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        train_cfg.max_tokens = int(max_tokens)
    set_seed(train_cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_path = Path(output_dir).expanduser()
    output_path.mkdir(parents=True, exist_ok=True)
    resume_checkpoint = None
    if resume:
        resume_path = Path(resume).expanduser().resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resume_checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        if resume_checkpoint.get("stage") not in (None, "pretraining"):
            raise ValueError("Only a pretraining checkpoint can resume pretraining.")

    tokenizer = _resolve_tokenizer(
        data_dir, output_path, resume, train_cfg, exclude_paths=exclusions
    )
    app_config.model.vocab_size = int(tokenizer.vocab_size)
    if resume_checkpoint is not None:
        saved_config = ModelConfig(**resume_checkpoint["model_config"])
        if saved_config.vocab_size != tokenizer.vocab_size:
            raise ValueError(
                "Resume checkpoint and tokenizer vocabulary do not match. "
                "Use tokenizer.json saved beside the checkpoint."
            )
        app_config.model = saved_config
    app_config.model.validate()
    tokenizer.save(output_path / "tokenizer.json")

    train_tokens = load_token_stream(
        data_dir,
        tokenizer,
        max_tokens=train_cfg.max_tokens,
        exclude_paths=exclude_paths,
    )
    sequence_length = app_config.model.max_seq_len
    if validation_data_dir is not None:
        val_tokens = load_token_stream(
            validation_data_dir,
            tokenizer,
            max_tokens=max(train_cfg.max_tokens // 5, sequence_length * 2 + 16),
        )
        if val_tokens.numel() < sequence_length + 2:
            raise ValueError("The separate validation corpus is too small for the configured context.")
    else:
        minimum = 2 * sequence_length + 4
        if train_tokens.numel() < minimum:
            raise ValueError(
                f"Corpus has {train_tokens.numel()} tokens; at least {minimum} are required. "
                "Add more licensed text/code or reduce max_seq_len."
            )
        split_at = max(
            sequence_length + 2,
            min(int(train_tokens.numel() * 0.90), train_tokens.numel() - sequence_length - 2),
        )
        val_tokens = train_tokens[split_at:]
        train_tokens = train_tokens[:split_at]

    train_loader = _make_loader(
        train_tokens, sequence_length, tokenizer.pad_id, train_cfg.batch_size,
        shuffle=True, workers=train_cfg.num_workers, pin_memory=device.type == "cuda",
    )
    val_loader = _make_loader(
        val_tokens, sequence_length, tokenizer.pad_id, train_cfg.batch_size,
        shuffle=False, workers=0, pin_memory=device.type == "cuda",
    )

    model = MasterAIModel(app_config.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=train_cfg.weight_decay,
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and not use_bf16
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    start_step = 0
    best_validation_loss = float("inf")
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state"])
        if resume_checkpoint.get("optimizer_state"):
            optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
        if resume_checkpoint.get("scaler_state") and use_scaler:
            scaler.load_state_dict(resume_checkpoint["scaler_state"])
        start_step = int(resume_checkpoint.get("step", 0))
        best_validation_loss = float(resume_checkpoint.get("best_validation_loss", float("inf")))
        if resume_checkpoint.get("rng_state") is not None:
            torch.set_rng_state(resume_checkpoint["rng_state"].cpu())
        if torch.cuda.is_available() and resume_checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(resume_checkpoint["cuda_rng_state"])

    if start_step >= train_cfg.max_steps:
        raise ValueError(
            f"Checkpoint is already at step {start_step}; requested max_steps is {train_cfg.max_steps}. "
            "Choose a larger --max-steps value to continue."
        )

    app_config.save(output_path / "training_config.json")
    metrics_path = output_path / "metrics.jsonl"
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
                inputs, targets = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                inputs, targets = next(loader_iter)
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with _autocast_context(device, autocast_dtype):
                _, loss = model(inputs, targets)
                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError("Non-finite or missing training loss; training stopped safely.")
                scaled_loss = loss / train_cfg.grad_accum_steps
            scaler.scale(scaled_loss).backward()
            accumulated_loss += float(loss.detach().item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        train_loss = accumulated_loss / train_cfg.grad_accum_steps
        progress.set_postfix(loss=f"{train_loss:.4f}", lr=f"{learning_rate:.2e}")

        completed_step = step + 1
        if completed_step % train_cfg.eval_interval == 0 or completed_step == train_cfg.max_steps:
            val_loss = estimate_loss(
                model, val_loader, device, autocast_dtype, train_cfg.eval_batches
            )
            progress.write(
                f"step={completed_step} train_loss={train_loss:.5f} validation_loss={val_loss:.5f}"
            )
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "step": completed_step,
                    "train_loss": train_loss,
                    "validation_loss": val_loss,
                    "learning_rate": learning_rate,
                }) + "\n")
            if val_loss < best_validation_loss:
                best_validation_loss = val_loss
                save_checkpoint(
                    output_path / "checkpoint_best.pt", model, optimizer, scaler,
                    completed_step, app_config, best_validation_loss,
                )
            save_checkpoint(
                output_path / "checkpoint_latest.pt", model, optimizer, scaler,
                completed_step, app_config, best_validation_loss,
            )

        if completed_step % train_cfg.save_interval == 0:
            save_checkpoint(
                output_path / f"checkpoint_step_{completed_step}.pt",
                model, optimizer, scaler, completed_step, app_config, best_validation_loss,
            )

    final_path = output_path / "checkpoint_final.pt"
    save_checkpoint(
        final_path, model, optimizer, scaler, train_cfg.max_steps,
        app_config, best_validation_loss,
    )
    save_checkpoint(
        output_path / "checkpoint_latest.pt", model, optimizer, scaler,
        train_cfg.max_steps, app_config, best_validation_loss,
    )
    print(f"Training complete. Final checkpoint: {final_path.resolve()}")
    print(f"Best validation loss: {best_validation_loss:.5f}")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MASTERAI from scratch.")
    parser.add_argument("--data", required=True, help="Directory containing licensed UTF-8 text/code files")
    parser.add_argument("--output", default="checkpoints")
    parser.add_argument("--config", default="configs/t4.json")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--validation-data", default=None, help="Separate held-out validation corpus")
    parser.add_argument("--max-steps", type=int, default=None, help="Override configured total training steps")
    parser.add_argument("--max-tokens", type=int, default=None, help="Override maximum tokens loaded from the corpus")
    parser.add_argument(
        "--exclude", action="append", default=[],
        help="Path inside the corpus root to exclude (repeat for multiple files)",
    )
    args = parser.parse_args()
    train(
        args.data, args.output, args.config, args.resume, args.exclude,
        validation_data_dir=args.validation_data,
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
    )


if __name__ == "__main__":
    main()
