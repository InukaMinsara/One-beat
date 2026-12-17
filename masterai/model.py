from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rotary(x: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
    """Apply RoPE using absolute positions, including cached decoding."""
    length = x.size(-2)
    head_dim = x.size(-1)
    device = x.device
    work_dtype = torch.float32
    inv_freq = 1.0 / (
        10000 ** (torch.arange(0, head_dim, 2, device=device, dtype=work_dtype) / head_dim)
    )
    positions = torch.arange(
        position_offset, position_offset + length, device=device, dtype=work_dtype
    )
    frequencies = torch.outer(positions, inv_freq)
    angles = torch.cat((frequencies, frequencies), dim=-1)
    cos = angles.cos().to(dtype=x.dtype)[None, None, :, :]
    sin = angles.sin().to(dtype=x.dtype)[None, None, :, :]
    return (x * cos) + (rotate_half(x) * sin)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = x * torch.rsqrt(variance + self.eps).to(dtype=x.dtype)
        return normalized * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout
        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)

    def _attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        past_length: int = 0,
    ) -> torch.Tensor:
        if self.n_kv_heads != self.n_heads:
            repeat_factor = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)

        query_length = q.size(-2)
        if past_length == 0:
            mask = None
            is_causal = True
        else:
            key_length = k.size(-2)
            query_positions = past_length + torch.arange(query_length, device=q.device)
            key_positions = torch.arange(key_length, device=q.device)
            mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
            is_causal = False

        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        q = self.q_proj(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rotary(q)
        k = apply_rotary(k)
        attended = self._attend(q, k, v)
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        return self.resid_dropout(self.out_proj(attended))

    def forward_cached(
        self,
        x: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch, length, width = x.shape
        q = self.q_proj(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)

        past_length = 0 if past_key_value is None else past_key_value[0].size(-2)
        q = apply_rotary(q, past_length)
        k = apply_rotary(k, past_length)
        if past_key_value is not None:
            k = torch.cat((past_key_value[0], k), dim=-2)
            v = torch.cat((past_key_value[1], v), dim=-2)

        present = (k, v)
        attended = self._attend(q, k, v, past_length=past_length)
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        return self.resid_dropout(self.out_proj(attended)), present


class SwiGLU(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        hidden = int((8 * dim) / 3)
        hidden = ((hidden + 63) // 64) * 64
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.d_model)
        self.mlp = SwiGLU(config.d_model, config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.mlp(self.mlp_norm(x))
        return x

    def forward_cached(
        self,
        x: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attention, present = self.attn.forward_cached(self.attn_norm(x), past_key_value)
        x = x + attention
        x = x + self.mlp(self.mlp_norm(x))
        return x, present


class MasterAIModel(nn.Module):
    """Decoder-only LM with RoPE, GQA, RMSNorm, SwiGLU and optional KV caching."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.size(1) > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {input_ids.size(1)} exceeds max_seq_len={self.config.max_seq_len}"
            )
        x = self.embedding_dropout(self.token_embedding(input_ids))
        for layer in self.layers:
            if self.training and self.config.gradient_checkpointing and torch.is_grad_enabled():
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.inference_mode()
    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        past_key_values: tuple[
            tuple[torch.Tensor, torch.Tensor], ...
        ] | None = None,
    ) -> tuple[torch.Tensor, tuple[tuple[torch.Tensor, torch.Tensor], ...]]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if not 1 <= input_ids.size(1) <= self.config.max_seq_len:
            raise ValueError("Cached forward sequence length is outside the model context")
        if past_key_values is not None and len(past_key_values) != len(self.layers):
            raise ValueError("KV cache layer count does not match this model")
        x = self.token_embedding(input_ids)
        presents: list[tuple[torch.Tensor, torch.Tensor]] = []
        for index, layer in enumerate(self.layers):
            past = None if past_key_values is None else past_key_values[index]
            x, present = layer.forward_cached(x, past)
            presents.append(present)
        return self.lm_head(self.final_norm(x)), tuple(presents)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.92,
        repetition_penalty: float = 1.08,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")
        if temperature < 0:
            raise ValueError("temperature must be >= 0 (0 selects greedy decoding)")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must be a non-empty [batch, sequence] tensor")
        if max_new_tokens == 0:
            return input_ids

        was_training = self.training
        self.eval()
        try:
            output = input_ids[:, -self.config.max_seq_len :]
            logits, cache = self.forward_with_cache(output)
            finished = torch.zeros(output.size(0), dtype=torch.bool, device=output.device)

            for step in range(max_new_tokens):
                next_logits = logits[:, -1, :].float().clone()
                if repetition_penalty != 1.0:
                    for row in range(output.size(0)):
                        seen = output[row].unique()
                        seen_logits = next_logits[row, seen]
                        next_logits[row, seen] = torch.where(
                            seen_logits > 0,
                            seen_logits / repetition_penalty,
                            seen_logits * repetition_penalty,
                        )

                if temperature == 0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    next_logits = next_logits / temperature
                    if top_k > 0:
                        count = min(top_k, next_logits.size(-1))
                        threshold = torch.topk(next_logits, count, dim=-1).values[:, -1, None]
                        next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(next_logits, descending=True, dim=-1)
                        sorted_probs = F.softmax(sorted_logits, dim=-1)
                        cumulative = sorted_probs.cumsum(dim=-1)
                        remove = cumulative > top_p
                        remove[:, 1:] = remove[:, :-1].clone()
                        remove[:, 0] = False
                        remove_mask = torch.zeros_like(remove).scatter(1, sorted_indices, remove)
                        next_logits = next_logits.masked_fill(remove_mask, float("-inf"))
                    probabilities = F.softmax(next_logits, dim=-1)
                    next_token = torch.multinomial(probabilities, num_samples=1)

                if eos_token_id is not None:
                    eos_fill = torch.full_like(next_token, eos_token_id)
                    next_token = torch.where(finished[:, None], eos_fill, next_token)
                output = torch.cat((output, next_token), dim=1)
                if eos_token_id is not None:
                    finished |= next_token.squeeze(1).eq(eos_token_id)
                    if bool(finished.all()):
                        break
                if step + 1 < max_new_tokens:
                    if cache[0][0].size(-2) >= self.config.max_seq_len:
                        logits, cache = self.forward_with_cache(
                            output[:, -self.config.max_seq_len :]
                        )
                    else:
                        logits, cache = self.forward_with_cache(next_token, cache)
            return output
        finally:
            self.train(was_training)
