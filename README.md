# MASTERAI

**MASTERAI** is a from-scratch, multilingual language-model research baseline built for reproducible experiments on Kaggle T4 GPUs.

This repository was initialized from an empty repository. It contains a small decoder-only Transformer, a lossless UTF-8 byte tokenizer, corpus loading, mixed-precision training, checkpoint/resume, a command-line chat loop, SQLite conversation memory, human-reviewed feedback storage, static codebase analysis, and a Kaggle notebook.

> **Important capability note:** this is a trainable research baseline, not a pretrained assistant and not a DeepSeek-class model. A randomly initialized model will produce poor output until it has been trained on a large, high-quality, legally usable corpus. A single Kaggle T4 session cannot reproduce frontier-scale pretraining. The default configuration is intentionally modest (about 13M parameters) so the pipeline can be tested and iterated.

## What is included

- Decoder-only causal Transformer with RMSNorm, rotary position embeddings, grouped-query attention, SwiGLU and tied embeddings.
- UTF-8 byte tokenizer. Sinhala, English and other Unicode scripts can be represented without an external tokenizer or vocabulary file. Byte-level tokenization is simple but less token-efficient than a trained subword tokenizer.
- Training with AdamW, warm-up + cosine learning-rate schedule, gradient accumulation, gradient clipping, mixed precision, validation loss and checkpoints.
- Checkpoint resume, evaluation/perplexity calculation, CLI chat modes (chat, code, reason).
- Local SQLite chat memory. Human feedback is stored for review and is **not** automatically treated as truth or used to change model weights.
- Static codebase inventory and Python AST syntax diagnostics.
- Kaggle notebook at kaggle/MASTERAI_Kaggle_T4.ipynb.

## Quick start (Kaggle)

1. Open the Kaggle notebook in kaggle/MASTERAI_Kaggle_T4.ipynb.
2. In Notebook settings, select a **GPU T4** accelerator.
3. Attach a text/code dataset as a Kaggle input. Check its licence and remove private, personal, secret, copyrighted or otherwise disallowed material.
4. Run the notebook cells. Training scans /kaggle/input for supported UTF-8 text and source-code files.
5. The final checkpoint is written to /kaggle/working/masterai-checkpoints/checkpoint_final.pt. Save the notebook version/output to retain it.

The initial T4 config is in configs/t4.json. Start with the default values; reduce batch_size, max_seq_len, or d_model if the available GPU memory is insufficient. Increase training steps only after checking runtime and validation loss.

## Run locally

Python 3.10+ is recommended.

~~~bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q
python -m masterai.train --data ./data --output ./checkpoints --config configs/t4.json
python -m masterai.chat --checkpoint ./checkpoints/checkpoint_final.pt --mode chat
~~~

Put UTF-8 .txt, .md, .py, .js, .ts, .jsonl and other supported files in ./data. The loader supports files listed in masterai/data.py. Do not put a model checkpoint inside the training data folder.

## Resume and evaluate

~~~bash
python -m masterai.train --data ./data --output ./checkpoints --config configs/t4.json --resume ./checkpoints/checkpoint_latest.pt
python -m masterai.evaluate --checkpoint ./checkpoints/checkpoint_final.pt --data ./validation-data
~~~

Validation loss and perplexity are useful language-model metrics, but they do not prove coding ability, factuality, Sinhala fluency or reasoning quality. Add separate held-out benchmarks for those capabilities before making performance claims.

## Chat modes

~~~bash
python -m masterai.chat --checkpoint ./checkpoints/checkpoint_final.pt --mode chat
~~~

Inside the chat loop, use /mode code, /mode reason, and /exit. These modes provide task instructions; they do not create specialist knowledge that the model has not learned during training.

## Static repository analysis

~~~bash
python scripts/analyze_repo.py ./path/to/repository --output report.json
~~~

This creates a source inventory, counts supported file extensions, reports Python classes/functions/imports and flags Python syntax errors. It does not execute source files or claim to perform semantic AI code review.

## Human-reviewed improvement loop

Use masterai.feedback.save_feedback(...) to store ratings and corrections. export_approved_examples(...) exports high-rated corrected examples for manual review. Inspect and deduplicate examples before adding them to a training corpus. This is a controlled data-curation workflow, not autonomous self-learning.

## Architecture

~~~text
UTF-8 corpus
   -> byte tokenizer (256 byte values + PAD/BOS/EOS)
   -> packed next-token training examples
   -> Transformer (RoPE + GQA + RMSNorm + SwiGLU)
   -> AdamW + mixed precision + validation
   -> checkpoint
   -> chat / code / reasoning prompt modes
~~~

## Current limitations

- No pretrained weights, external AI APIs, retrieval service or web browsing.
- The byte tokenizer represents every Unicode script but is inefficient for long contexts.
- The model has no KV cache; generation recomputes the context each token and is intended for experiments.
- SQLite memory stores recent conversation records; it is not a semantic vector database.
- The CLI uses prompt modes, not a separately trained coding or reasoning expert.
- High-quality multilingual and programming performance requires substantial, carefully licensed data, training time, evaluation, and iteration.
- A Kaggle T4 is a useful development/training target, not enough to guarantee frontier-level intelligence.

## Repository layout

~~~text
masterai/       model, tokenizer, data, training, chat, memory, evaluation
configs/        Kaggle T4 training configuration
kaggle/         Kaggle notebook
scripts/        corpus preparation and repository analysis helpers
tests/          tokenizer, model and analysis smoke tests
docs/           project scope and capability claims
~~~

## License and data

Project code is released under the MIT License. Training data is not included; each dataset retains its own licence and terms. You are responsible for verifying that data is suitable for model training.
