# MASTERAI

**Release track: v0.2.0 — advanced training pipeline.**

A from-scratch multilingual language-model research project with a Kaggle T4 training path.

MASTERAI does not download pretrained model weights or call another AI API. The model starts from random initialization. The repository provides the engineering pipeline needed to train, fine-tune, evaluate and chat with a checkpoint.

> **Capability honesty:** source code and a tokenizer do not equal a trained assistant. A fresh checkpoint will not chat well until it has seen a large, high-quality corpus and curated instruction data. This project is a small research model, not a DeepSeek/ChatGPT-scale model. A Kaggle T4 is suitable for iterative experiments, not frontier-scale pretraining.

## v0.2 engineering upgrades

- Corpus-trained byte-level BPE tokenizer with byte fallback coverage for Sinhala and other Unicode scripts.
- 2,048-token context configuration (up from 1,024), grouped-query attention, RoPE, RMSNorm and SwiGLU.
- Optional activation checkpointing for lower training activation memory.
- Per-layer KV cache for faster autoregressive decoding.
- Top-p, top-k, repetition-penalty and greedy decoding, with EOS stopping.
- Pretraining checkpoint/resume and held-out validation split without token overlap.
- Supervised fine-tuning (SFT) for multi-turn chat, coding, mathematics, reasoning and multilingual instruction datasets.
- Session-scoped SQLite memory with explicit saved facts, search, forget and clear controls.
- Static repository inventory and Python syntax analysis.
- Automated tests for tokenizer, model, cache, SFT data and memory behavior.

## Kaggle T4 workflow

1. Open kaggle/MASTERAI_Kaggle_T4.ipynb.
2. Select a GPU T4 accelerator in Kaggle notebook settings.
3. Attach a licensed UTF-8 dataset containing text and code. Remove confidential or personal information.
4. Run the notebook. It trains a byte-level BPE tokenizer from the attached corpus, initializes a new Transformer and trains it from scratch.
5. The base checkpoint is written to /kaggle/working/masterai-checkpoints/checkpoint_final.pt.
6. For instruction tuning, set SFT_JSONL in the optional SFT cell to the path of a curated JSONL instruction dataset. The resulting checkpoint is written to /kaggle/working/masterai-sft/checkpoint_sft_final.pt.

The T4 defaults are in configs/t4.json: 8,192 tokenizer target vocabulary, 2,048 context, 384 hidden dimension, 8 layers, batch size 2 and gradient accumulation 16. These are starting settings, not a promise that every Kaggle T4 session will fit or complete within a fixed duration. Reduce batch size or context length if CUDA runs out of memory. Checkpoint files are saved periodically.

## Local installation

Python 3.10+ is recommended.

~~~bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q
~~~

## Train the base model

Add UTF-8 text/code files under ./data, then run:

~~~bash
python -m masterai.train --data ./data --output ./checkpoints --config configs/t4.json
~~~

The BPE tokenizer is trained from the supplied corpus and saved beside the checkpoint as tokenizer.json. Keep that file with every checkpoint. To continue from the latest checkpoint:

~~~bash
python -m masterai.train --data ./data --output ./checkpoints --config configs/t4.json --resume ./checkpoints/checkpoint_latest.pt
~~~

When the SFT JSONL file is stored inside the same corpus directory, exclude it from base-model pretraining and tokenizer training to prevent evaluation leakage:

~~~bash
python -m masterai.train --data ./data --output ./checkpoints --config configs/t4.json --exclude ./data/instructions.jsonl
~~~

## Supervised instruction fine-tuning

Pretraining teaches next-token patterns. It does not by itself teach the model to follow instructions or behave like a conversational assistant. Prepare a curated UTF-8 JSONL dataset using one of the formats in docs/SFT_DATA_FORMAT.md, then run:

~~~bash
python -m masterai.sft \
  --checkpoint ./checkpoints/checkpoint_final.pt \
  --data ./data/instructions.jsonl \
  --output ./sft-checkpoints \
  --epochs 1 \
  --batch-size 2 \
  --learning-rate 0.00005
~~~

Exclude instruction-tuning and evaluation files from base pretraining using the `--exclude` argument. The Kaggle notebook passes the optional SFT file as an exclusion automatically.

The SFT dataset supports:
- prompt/completion
- instruction/input/output
- multi-turn messages with role/content pairs
- task labels such as chat, code, reason and math

Prompt tokens are masked from the SFT loss; the model is trained to produce the assistant response. Validation examples are held out from optimizer updates. The selected checkpoint is checkpoint_sft_final.pt. Retain the matching tokenizer.json beside it.

## Chat

~~~bash
python -m masterai.chat --checkpoint ./sft-checkpoints/checkpoint_sft_final.pt --mode chat
~~~

Modes: chat, code, reason.

Interactive commands:
- /mode chat|code|reason
- /remember TEXT — save an explicit fact to the current session
- /find TEXT — search this session's memory
- /forget TEXT — remove matching memory items
- /history — view recent session history
- /new — start a separate session
- /clear — clear the current session's stored records
- /exit

Memory is stored locally in SQLite and does not update model weights. Separate sessions are isolated by default.

## Evaluate a checkpoint

Use a held-out corpus that was not used for tokenizer training, pretraining or SFT:

~~~bash
python -m masterai.evaluate --checkpoint ./sft-checkpoints/checkpoint_sft_final.pt --data ./held-out-data
~~~

Perplexity measures next-token prediction, not whether the assistant is useful, factual, safe, fluent in Sinhala or good at coding. Maintain separate, task-specific evaluation sets and compare them across checkpoints.

## Static codebase analysis

~~~bash
python scripts/analyze_repo.py ./path/to/repository --output report.json
~~~

This inventories supported code files, counts extensions and Python symbols, and flags Python syntax errors. It does not execute repository code or replace a trained semantic code-review model.

## Data quality and safety

Training data is not bundled. Use data with terms that permit model training. Do not include API keys, passwords, private conversations, personal records, confidential code or other sensitive information. Deduplicate data and keep held-out evaluation examples separate. A Unicode-capable tokenizer does not teach languages by itself: include reviewed Sinhala, English and other language examples in both pretraining and SFT datasets.

## Repository layout

~~~text
masterai/       model, tokenizers, data, training, SFT, chat, memory, evaluation
configs/        Kaggle T4 configuration
kaggle/         Kaggle T4 notebook
scripts/        corpus preparation and repository analysis helpers
tests/          unit and smoke tests
docs/           SFT data format and v0.2 upgrade notes
~~~

## License

Project code is released under MIT. Training datasets are not included; each source retains its own licence and terms.
