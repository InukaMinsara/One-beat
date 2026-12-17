from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .config import ModelConfig
from .memory import MemoryStore
from .model import MasterAIModel
from .tokenizer import BOS_ID, ByteTokenizer


MODE_GUIDANCE = {
    "chat": "You are MASTERAI, a helpful multilingual assistant. Be clear and honest about uncertainty.",
    "code": "You are MASTERAI in coding mode. Analyze requirements, explain assumptions, write correct maintainable code, and state limitations.",
    "reason": "You are MASTERAI in reasoning mode. Solve carefully, show concise steps, verify conclusions, and do not invent facts.",
}


def load_model(checkpoint_path: str, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = ModelConfig(**checkpoint["model_config"])
    model = MasterAIModel(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def respond(
    model: MasterAIModel,
    prompt: str,
    mode: str = "chat",
    max_new_tokens: int = 160,
    temperature: float = 0.7,
    top_k: int = 40,
    memory: MemoryStore | None = None,
) -> str:
    if mode not in MODE_GUIDANCE:
        raise ValueError(f"Unknown mode: {mode}")
    memory_text = ""
    if memory:
        memories = memory.recent(5)
        if memories:
            memory_text = "\n".join(f"- {kind}: {content}" for kind, content in memories)
    full_prompt = (
        f"[SYSTEM]\n{MODE_GUIDANCE[mode]}\n"
        f"[MEMORY]\n{memory_text}\n"
        f"[USER]\n{prompt}\n[ASSISTANT]\n"
    )
    tokenizer = ByteTokenizer()
    device = next(model.parameters()).device
    input_ids = torch.tensor(
        [tokenizer.encode(full_prompt, add_bos=True)], dtype=torch.long, device=device
    )
    output = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )[0].tolist()
    return tokenizer.decode(output[len(input_ids[0]) :]).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a trained MASTERAI checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=sorted(MODE_GUIDANCE), default="chat")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--no-memory", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)
    memory = None if args.no_memory else MemoryStore()
    print("MASTERAI ready. Type /exit to quit; /mode chat|code|reason changes mode.")
    mode = args.mode
    while True:
        try:
            prompt = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not prompt:
            continue
        if prompt == "/exit":
            break
        if prompt.startswith("/mode "):
            requested = prompt.split(maxsplit=1)[1].strip()
            if requested in MODE_GUIDANCE:
                mode = requested
                print(f"Mode set to {mode}")
            else:
                print("Available modes: chat, code, reason")
            continue
        answer = respond(
            model,
            prompt,
            mode,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
            memory,
        )
        print(f"\nMASTERAI> {answer}")
        if memory:
            memory.add("user", prompt)
            memory.add("assistant", answer)


if __name__ == "__main__":
    main()
