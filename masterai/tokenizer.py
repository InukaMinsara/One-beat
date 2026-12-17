"""A lossless UTF-8 byte tokenizer with explicit special-token IDs.

This deliberately simple tokenizer can represent every Unicode script without an
external vocabulary. It is a baseline, not a compression-efficient production tokenizer.
"""

from __future__ import annotations

from dataclasses import dataclass

PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
BYTE_VOCAB_SIZE = 259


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

    def save(self, path: str) -> None:
        # The tokenizer is fully specified by code; this method writes a readable manifest.
        import json
        from pathlib import Path

        Path(path).write_text(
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
