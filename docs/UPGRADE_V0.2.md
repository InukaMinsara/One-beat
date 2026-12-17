# MASTERAI v0.2 engineering upgrade

This upgrade strengthens the existing from-scratch project rather than adding pretrained model weights.

## Model and decoding

- Adds corpus-trained byte-level BPE to compress multilingual text into fewer tokens while retaining byte fallback coverage.
- Extends the default context window to 2,048 tokens.
- Adds activation checkpointing for lower training activation memory.
- Adds per-layer KV cache for faster autoregressive decoding.
- Adds top-p sampling, repetition penalty, greedy decoding and EOS stopping.
- Preserves the legacy byte tokenizer so older v0.1 checkpoints can still be loaded when their original tokenizer manifest is available.

## Training

- Keeps pretraining weights randomly initialized.
- Adds a dedicated supervised fine-tuning stage for chat, coding, reasoning and multilingual instruction datasets.
- Masks prompt tokens so SFT loss is computed only on assistant responses.
- Adds tokenizer persistence and checkpoint compatibility checks.
- Uses a non-overlapping pretraining train/validation split.
- Adds explicit small-corpus checks and padding-label masking.

## Memory and user experience

- Adds session-scoped conversation memory, persistent facts, search, forget and clear operations.
- Prevents separate chat sessions from sharing their stored history by default.
- Truncates excessive memory entries in the prompt builder to protect the context window.

## Capability limits

A tokenizer that covers multiple scripts does not itself teach those languages. The model needs high-quality multilingual training data and sufficient optimization. The added SFT pipeline is an enabling workflow; no chat, coding or reasoning level is claimed until a trained checkpoint is evaluated on held-out benchmarks.
