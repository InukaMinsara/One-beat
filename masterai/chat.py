from __future__ import annotations

import argparse
import uuid
from pathlib import Path

import torch

from .config import ModelConfig
from .memory import MemoryStore
from .model import MasterAIModel
from .tokenizer import ByteTokenizer, load_tokenizer


MODE_GUIDANCE = {
    "chat": (
        "You are MASTERAI, a helpful multilingual assistant. Reply in the language used by "
        "the user unless asked otherwise. Be natural, clear, accurate and honest about uncertainty. "
        "Use prior conversation only when relevant."
    ),
    "code": (
        "You are MASTERAI in expert coding-assistant mode. Clarify requirements from context, "
        "inspect constraints, design maintainable solutions, explain important trade-offs, and "
        "provide complete runnable code when asked. Never claim code was tested unless it was."
    ),
    "reason": (
        "You are MASTERAI in careful problem-solving mode. Break complex problems into steps, "
        "check assumptions and calculations, compare alternatives, and state uncertainty rather "
        "than inventing facts."
    ),
}


def load_model(checkpoint_path: str, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = ModelConfig(**checkpoint["model_config"])
    model = MasterAIModel(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    tokenizer_path = Path(checkpoint_path).expanduser().resolve().parent / "tokenizer.json"
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError(
            "Tokenizer vocabulary does not match the checkpoint. "
            "Keep tokenizer.json beside the model checkpoint."
        )
    return model, tokenizer


def build_prompt(
    prompt: str,
    mode: str,
    memory: MemoryStore | None = None,
    session_id: str = "default",
    history_limit: int = 16,
) -> str:
    if mode not in MODE_GUIDANCE:
        raise ValueError(f"Unknown mode: {mode}")
    memory_text = ""
    if memory is not None:
        facts = memory.facts(session_id=session_id, limit=12)
        recent = memory.recent(max(0, history_limit), session_id=session_id) if history_limit else []
        parts = []
        if facts:
            parts.append("Relevant saved facts:\n" + "\n".join(f"- {fact}" for fact in facts))
        if recent:
            parts.append(
                "Recent conversation:\n"
                + "\n".join(f"[{role.upper()}]\n{text}" for role, text in recent)
            )
        memory_text = "\n\n".join(parts)
    return (
        f"[SYSTEM]\n{MODE_GUIDANCE[mode]}\n"
        f"[MEMORY]\n{memory_text}\n"
        f"[USER]\n{prompt.strip()}\n"
        "[ASSISTANT]\n"
    )


def respond(
    model: MasterAIModel,
    prompt: str,
    mode: str = "chat",
    max_new_tokens: int = 192,
    temperature: float = 0.7,
    top_k: int = 50,
    memory: MemoryStore | None = None,
    *,
    tokenizer=None,
    top_p: float = 0.92,
    repetition_penalty: float = 1.08,
    session_id: str = "default",
) -> str:
    tokenizer = tokenizer or ByteTokenizer()
    device = next(model.parameters()).device
    encoded: list[int] = []
    for history_limit in (16, 12, 8, 4, 0):
        full_prompt = build_prompt(
            prompt,
            mode,
            memory,
            session_id,
            history_limit=history_limit,
        )
        encoded = tokenizer.encode(full_prompt, add_bos=True)
        if len(encoded) <= model.config.max_seq_len:
            break
    if len(encoded) > model.config.max_seq_len:
        encoded = [tokenizer.bos_id] + encoded[-(model.config.max_seq_len - 1) :]
    input_ids = torch.tensor([encoded], dtype=torch.long, device=device)
    output = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        eos_token_id=tokenizer.eos_id,
    )[0].tolist()
    generated = output[len(encoded) :]
    return tokenizer.decode(generated).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a trained MASTERAI checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=sorted(MODE_GUIDANCE), default="chat")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--session", default="default")
    parser.add_argument("--no-memory", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model(args.checkpoint, device)
    memory = None if args.no_memory else MemoryStore()
    session_id = args.session
    print(
        "MASTERAI ready. Commands: /exit, /mode chat|code|reason, /new, "
        "/remember TEXT, /forget TEXT, /find TEXT, /history, /clear."
    )
    mode = args.mode
    while True:
        try:
            user_text = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not user_text:
            continue
        if user_text == "/exit":
            break
        if user_text.startswith("/mode "):
            requested = user_text.split(maxsplit=1)[1].strip()
            if requested in MODE_GUIDANCE:
                mode = requested
                print(f"Mode set to {mode}")
            else:
                print("Available modes: chat, code, reason")
            continue
        if user_text == "/new":
            session_id = uuid.uuid4().hex[:12]
            print(f"Started a new conversation session: {session_id}")
            continue
        if user_text.startswith("/remember "):
            if memory is None:
                print("Memory is disabled. Start without --no-memory to use it.")
            else:
                fact = user_text[len("/remember ") :].strip()
                memory.add_fact(fact, session_id=session_id)
                print("Saved to this session's memory.")
            continue
        if user_text.startswith("/forget "):
            if memory is None:
                print("Memory is disabled.")
            else:
                removed = memory.forget(
                    user_text[len("/forget ") :], session_id=session_id
                )
                print(f"Removed {removed} matching memory item(s).")
            continue
        if user_text.startswith("/find "):
            if memory is None:
                print("Memory is disabled.")
            else:
                matches = memory.search(
                    user_text[len("/find ") :], session_id=session_id, limit=10
                )
                for role, text in matches:
                    print(f"\n[{role.upper()}] {text}")
                if not matches:
                    print("No matching memory items.")
            continue
        if user_text == "/history":
            if memory is None:
                print("Memory is disabled.")
            else:
                for role, text in memory.recent(20, session_id=session_id):
                    print(f"\n[{role.upper()}] {text}")
            continue
        if user_text == "/clear":
            if memory is None:
                print("Memory is disabled.")
            else:
                removed = memory.clear_session(session_id=session_id)
                print(f"Cleared {removed} item(s) from this session.")
            continue

        answer = respond(
            model,
            user_text,
            mode,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
            memory,
            tokenizer=tokenizer,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            session_id=session_id,
        )
        print(f"\nMASTERAI> {answer}")
        if memory:
            memory.add("user", user_text, session_id=session_id)
            memory.add("assistant", answer, session_id=session_id)


if __name__ == "__main__":
    main()
