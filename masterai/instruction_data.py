from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from .tokenizer import ByteTokenizer


ROLE_LABELS = {
    "system": "SYSTEM",
    "developer": "SYSTEM",
    "user": "USER",
    "assistant": "ASSISTANT",
    "tool": "TOOL",
}


def _normalize_message(message: dict[str, Any]) -> tuple[str, str]:
    role = str(message.get("role", "user")).lower().strip()
    content = message.get("content", "")
    if isinstance(content, list):
        content = "\n".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in content
        )
    return role, str(content).strip()


def render_instruction_record(record: dict[str, Any]) -> tuple[str, str] | None:
    """Convert common instruction JSONL schemas to one prompt/target pair."""
    if isinstance(record.get("messages"), list):
        messages = [_normalize_message(item) for item in record["messages"] if isinstance(item, dict)]
        assistant_positions = [i for i, item in enumerate(messages) if item[0] == "assistant" and item[1]]
        if not assistant_positions:
            return None
        target_position = assistant_positions[-1]
        target = messages[target_position][1]
        history = messages[:target_position]
        if not history:
            return None
        prompt = "".join(
            f"[{ROLE_LABELS.get(role, 'USER')}]\n{content}\n"
            for role, content in history
            if content
        )
        prompt += "[ASSISTANT]\n"
        return prompt, target

    target = str(
        record.get("completion", record.get("response", record.get("output", "")))
    ).strip()
    user_prompt = str(record.get("prompt", "")).strip()
    if not user_prompt:
        instruction = str(record.get("instruction", record.get("question", ""))).strip()
        extra_input = str(record.get("input", "")).strip()
        user_prompt = instruction
        if extra_input:
            user_prompt = f"{instruction}\n\nAdditional input:\n{extra_input}"
    if not user_prompt or not target:
        return None

    task = str(record.get("task", "chat")).strip().lower()
    system = str(record.get("system", "")).strip()
    if not system:
        system = {
            "code": "You are a careful programming assistant. Produce correct, maintainable code.",
            "reason": "Solve carefully, check assumptions, and explain the result.",
            "math": "Solve the problem accurately and verify the calculation.",
            "chat": "You are a helpful multilingual assistant. Reply naturally in the user's language.",
        }.get(task, "You are a helpful, accurate assistant.")
    prompt = f"[SYSTEM]\n{system}\n[USER]\n{user_prompt}\n[ASSISTANT]\n"
    return prompt, target


class InstructionDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """SFT examples with loss applied only to assistant target tokens."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer=None,
        max_seq_len: int = 2048,
        max_examples: int = 1_000_000,
    ) -> None:
        self.tokenizer = tokenizer or ByteTokenizer()
        self.max_seq_len = int(max_seq_len)
        self.examples: list[tuple[list[int], list[int]]] = []
        path = Path(jsonl_path)
        if not path.is_file():
            raise FileNotFoundError(f"Instruction dataset not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if len(self.examples) >= max_examples:
                    break
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSONL at {path}:{line_number}: {error}") from error
                if not isinstance(record, dict):
                    continue
                pair = render_instruction_record(record)
                if pair is None:
                    continue
                prompt, answer = pair
                prompt_ids = self.tokenizer.encode(prompt, add_bos=True)
                answer_ids = self.tokenizer.encode(answer)
                if not answer_ids:
                    continue
                # Keep the end of a long prompt and reserve at least one target token.
                max_total = self.max_seq_len + 1
                if len(prompt_ids) >= max_total:
                    prompt_ids = [self.tokenizer.bos_id] + prompt_ids[-(max_total - 2) :]
                available_answer = max_total - len(prompt_ids) - 1
                if available_answer < 1:
                    prompt_ids = prompt_ids[: max_total - 2]
                    available_answer = 1
                answer_ids = answer_ids[:available_answer]
                full_ids = prompt_ids + answer_ids + [self.tokenizer.eos_id]
                input_ids = full_ids[:-1]
                targets = full_ids[1:]
                prompt_target_count = len(prompt_ids) - 1
                targets[:prompt_target_count] = [-100] * prompt_target_count
                self.examples.append((input_ids, targets))
        if not self.examples:
            raise ValueError(
                "No valid instruction examples found. Use JSONL with prompt/completion, "
                "instruction/output, or messages[{role,content}]."
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        inputs, targets = self.examples[index]
        return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


def make_sft_collate(pad_id: int):
    def collate(batch: list[tuple[torch.Tensor, torch.Tensor]]):
        max_length = max(inputs.numel() for inputs, _ in batch)
        input_batch = torch.full((len(batch), max_length), pad_id, dtype=torch.long)
        target_batch = torch.full((len(batch), max_length), -100, dtype=torch.long)
        for index, (inputs, targets) in enumerate(batch):
            input_batch[index, : inputs.numel()] = inputs
            target_batch[index, : targets.numel()] = targets
        return input_batch, target_batch

    return collate
