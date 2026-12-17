"""Multilingual tokenizers trained or defined locally for MASTERAI.

ByteTokenizer is retained for compatibility with the first checkpoints.
BPETokenizer trains its own byte-level BPE vocabulary from the supplied corpus;
it downloads no model or pretrained tokenizer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
BYTE_VOCAB_SIZE = 259

TEXT_EXTENSIONS = {
    ".txt", ".md", ".rst", ".py", ".js", ".jsx", ".ts", ".tsx", ".java",
    ".c", ".h", ".cpp", ".hpp", ".rs", ".go", ".html", ".css", ".json",
    ".jsonl", ".yaml", ".yml", ".toml", ".sql", ".sh", ".xml", ".csv",
    ".ipynb",
}


@dataclass(frozen=True)
class ByteTokenizer:
    vocab_size: int = BYTE_VOCAB_SIZE
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        tokens = list(text.encode("utf-8", errors="replace"))
        if add_bos:
            tokens.insert(0, self.bos_id)
        if add_eos:
            tokens.append(self.eos_id)
        return tokens

    def decode(self, tokens: list[int] | tuple[int, ...], *, skip_special: bool = True) -> str:
        raw = bytearray()
        for token in tokens:
            value = int(token)
            if 0 <= value <= 255:
                raw.append(value)
            elif not skip_special:
                marker = {
                    self.pad_id: "<PAD>",
                    self.bos_id: "<BOS>",
                    self.eos_id: "<EOS>",
                }.get(value, "<SPECIAL>")
                raw.extend(marker.encode("ascii"))
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {
                    "type": "utf8_byte",
                    "vocab_size": self.vocab_size,
                    "pad_id": self.pad_id,
                    "bos_id": self.bos_id,
                    "eos_id": self.eos_id,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


class BPETokenizer:
    """A corpus-trained byte-level BPE tokenizer with a byte fallback alphabet."""

    def __init__(self, tokenizer) -> None:
        self._tokenizer = tokenizer
        self.pad_id = self._required_id("[PAD]")
        self.bos_id = self._required_id("[BOS]")
        self.eos_id = self._required_id("[EOS]")
        self.unk_id = self._required_id("[UNK]")
        self.vocab_size = int(tokenizer.get_vocab_size())

    def _required_id(self, token: str) -> int:
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"Tokenizer is missing required special token: {token}")
        return int(token_id)

    @classmethod
    def train_from_directory(
        cls,
        directory: str | Path,
        *,
        vocab_size: int = 8192,
        min_frequency: int = 2,
        max_training_bytes: int = 50_000_000,
        exclude_paths: Iterable[str | Path] = (),
    ) -> "BPETokenizer":
        try:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        except ImportError as error:
            raise RuntimeError(
                "The BPE tokenizer requires the 'tokenizers' package. Install project requirements."
            ) from error

        root = Path(directory)
        if not root.exists():
            raise FileNotFoundError(f"Tokenizer training directory not found: {root}")
        if vocab_size < 300:
            raise ValueError("BPE vocab_size must be at least 300")
        if max_training_bytes < 1024:
            raise ValueError("max_training_bytes must be at least 1024")

        tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=["[PAD]", "[BOS]", "[EOS]", "[UNK]"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )

        excluded = [Path(item).expanduser().resolve() for item in exclude_paths]

        def is_excluded(path: Path) -> bool:
            resolved = path.resolve()
            return any(
                resolved == item or (item.is_dir() and item in resolved.parents)
                for item in excluded
            )

        def corpus_iterator() -> Iterable[str]:
            consumed = 0
            if root.is_file():
                candidates = [root] if not is_excluded(root) else []
            else:
                candidates = sorted(
                    path for path in root.rglob("*")
                    if path.is_file()
                    and path.suffix.lower() in TEXT_EXTENSIONS
                    and not is_excluded(path)
                    and not any(
                        part in {".git", "__pycache__", ".venv", "venv", "node_modules"}
                        for part in path.parts
                    )
                )
            for path in candidates:
                if consumed >= max_training_bytes:
                    break
                try:
                    with path.open("rb") as handle:
                        while consumed < max_training_bytes:
                            raw = handle.read(min(65536, max_training_bytes - consumed))
                            if not raw:
                                break
                            consumed += len(raw)
                            text = raw.decode("utf-8", errors="replace")
                            if text.strip():
                                yield text
                except OSError:
                    continue

        tokenizer.train_from_iterator(
            corpus_iterator(),
            trainer=trainer,
        )
        if tokenizer.get_vocab_size() <= 260:
            raise ValueError(
                "The corpus did not produce a useful BPE vocabulary. Add more text/code data."
            )
        return cls(tokenizer)

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        try:
            from tokenizers import Tokenizer
        except ImportError as error:
            raise RuntimeError("Install 'tokenizers' to load a BPE tokenizer.") from error
        return cls(Tokenizer.from_file(str(path)))

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids = self._tokenizer.encode(text).ids
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, tokens: list[int] | tuple[int, ...], *, skip_special: bool = True) -> str:
        return self._tokenizer.decode([int(token) for token in tokens], skip_special_tokens=skip_special)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(target))


def load_tokenizer(path: str | Path):
    """Load a saved BPE tokenizer or a legacy byte-tokenizer manifest."""
    source = Path(path)
    if source.exists():
        try:
            metadata = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}
        if metadata.get("type") == "utf8_byte":
            return ByteTokenizer(
                vocab_size=int(metadata.get("vocab_size", BYTE_VOCAB_SIZE)),
                pad_id=int(metadata.get("pad_id", PAD_ID)),
                bos_id=int(metadata.get("bos_id", BOS_ID)),
                eos_id=int(metadata.get("eos_id", EOS_ID)),
            )
        return BPETokenizer.load(source)
    return ByteTokenizer()
