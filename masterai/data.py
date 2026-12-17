from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import Dataset

from .tokenizer import ByteTokenizer, TEXT_EXTENSIONS


def iter_text_files(
    root: str | Path,
    exclude_paths: Iterable[str | Path] = (),
) -> Iterable[Path]:
    base = Path(root)
    excluded = {Path(item).expanduser().resolve() for item in exclude_paths}
    if base.is_file():
        if base.suffix.lower() in TEXT_EXTENSIONS and base.resolve() not in excluded:
            yield base
        return
    if not base.exists():
        raise FileNotFoundError(f"Data directory does not exist: {base}")
    for path in sorted(base.rglob("*")):
        if (
            not path.is_file()
            or path.suffix.lower() not in TEXT_EXTENSIONS
            or path.resolve() in excluded
        ):
            continue
        if any(part in {".git", "__pycache__", ".venv", "venv", "node_modules"} for part in path.parts):
            continue
        yield path


def load_token_stream(
    root: str | Path,
    tokenizer,
    *,
    max_tokens: int = 20_000_000,
    exclude_paths: Iterable[str | Path] = (),
) -> torch.Tensor:
    """Encode a bounded UTF-8 corpus into a single token stream."""
    if max_tokens < 32:
        raise ValueError("max_tokens must be at least 32")
    tokens: list[int] = []
    files_seen = 0
    for path in iter_text_files(root, exclude_paths=exclude_paths):
        remaining = max_tokens - len(tokens)
        if remaining <= 1:
            break
        try:
            with path.open("rb") as handle:
                raw_budget = remaining if tokenizer.vocab_size <= 259 else min(50_000_000, max(65_536, remaining * 6))
                raw = handle.read(raw_budget)
        except OSError:
            continue
        if not raw:
            continue
        text = raw.decode("utf-8", errors="replace")
        if not text.strip():
            continue
        encoded = tokenizer.encode(text)
        if not encoded:
            continue
        files_seen += 1
        tokens.extend(encoded[: remaining - 1])
        tokens.append(tokenizer.eos_id)
    if files_seen == 0 or len(tokens) < 32:
        raise ValueError(
            f"No usable text corpus found in {root}. Add licensed .txt/.md/code files."
        )
    return torch.tensor(tokens, dtype=torch.long)


class PackedTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, tokens: torch.Tensor, seq_len: int, pad_id: int = 256) -> None:
        if tokens.numel() <= seq_len + 1:
            raise ValueError(
                f"Corpus has {tokens.numel()} tokens; need more than {seq_len + 1}."
            )
        self.tokens = tokens
        self.seq_len = seq_len
        self.pad_id = int(pad_id)
        self.length = (tokens.numel() - 1 + seq_len - 1) // seq_len

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = index * self.seq_len
        chunk = self.tokens[start : start + self.seq_len + 1]
        original_length = chunk.numel()
        if original_length < self.seq_len + 1:
            chunk = torch.nn.functional.pad(
                chunk, (0, self.seq_len + 1 - original_length), value=self.pad_id
            )
        inputs = chunk[:-1]
        targets = chunk[1:].clone()
        if original_length < self.seq_len + 1:
            targets[max(0, original_length - 1) :] = -100
        return inputs, targets
