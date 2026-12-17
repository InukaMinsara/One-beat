# MASTERAI

**Development track: v0.3 — research assistant engineering release**

MASTERAI is a from-scratch multilingual language-model project. It contains a randomly initialized decoder-only Transformer, corpus-trained byte-level BPE tokenizer, pretraining and resume pipeline, supervised fine-tuning, instruction benchmarking, session memory, local document retrieval, and a command-line chat interface.

MASTERAI does **not** load pretrained model weights or call another AI provider. All learned language capability must come from the datasets supplied and the training actually completed.

> **Honest capability statement:** this repository is a research model and training system, not a GPT-6.3 Astra equivalent. A Kaggle T4 can run experiments and train this relatively small architecture; it cannot reproduce frontier-model capability by itself. The repository does not contain a trained final checkpoint. You must supply licensed data, run pretraining, curate instruction data, run SFT, and evaluate the result.

## Included capabilities

- **Text generation:** autoregressive Transformer with RoPE, grouped-query attention, RMSNorm, SwiGLU and KV-cache decoding.
- **Multilingual tokenization:** BPE tokenizer trained from the supplied corpus with byte fallback, including Unicode and Sinhala script support. Unicode support alone does not teach a language; representative data is required.
- **Training:** mixed-precision GPU training, gradient accumulation, gradient clipping, cosine learning-rate schedule, validation loss, periodic checkpoints and resumable training.
- **Instruction tuning:** JSONL prompt/completion, instruction/input/output and multi-turn message formats. Prompt loss is masked so training focuses on assistant responses.
- **Evaluation:** held-out next-token loss/perplexity and a separate prompt/reference benchmark with exact-match and token-F1 reporting.
- **Local document retrieval:** index supported text/code files and retrieve relevant chunks into the chat prompt. Documents remain in a local SQLite database. Retrieved content is treated as untrusted reference text.
- **Session memory:** local SQLite conversation history and explicit facts, with commands to search, forget or clear a session.
- **Safe calculator:** arithmetic expression evaluator for basic numeric operations; it does not execute Python or shell commands.
- **Feedback curation:** human ratings and corrected answers can be exported to an SFT JSONL file. Feedback never changes model weights automatically.
- **Codebase inspection:** a static Python/repository inventory helper.

## What is not implemented

This release is text-only. It does not understand image pixels, does not parse arbitrary PDFs, does not browse the live web, and does not autonomously execute shell/code tools. The local knowledge index supports text and source-code files listed in `masterai/tokenizer.py`. These limitations are explicit rather than simulated by a prompt.

## Large-model development track (v0.4)

MASTERAI now defines architecture blueprints from the existing T4 research baseline through approximately 120M, 363M, 1.08B, 3.06B and 7.09B parameters. These are model-capacity designs, not already-trained bots.

Inspect their parameter and resource estimates:

~~~bash
masterai-scale --all
masterai-scale --profile 7b --json
~~~

The estimates distinguish FP16 inference weight storage from an approximate AdamW model-state floor. They do not include the full training activation/workspace memory. The present trainer remains single-process/single-device: do **not** try to train the 120M–7B blueprints on a Kaggle T4. Multi-GPU sharded training and its checkpoint/resume tests are required before those profiles become executable large-scale training runs.

Read [docs/LARGE_SCALE_ROADMAP.md](docs/LARGE_SCALE_ROADMAP.md) for the scale plan and hardware caveats. `configs/scales/` contains model-dimension blueprints only; `configs/t4.json` remains the supported T4 training preset.

## Hardware and model configuration

The Kaggle T4 configuration is in `configs/t4.json`:

- 8,192 target tokenizer vocabulary
- 384 hidden dimension
- 8 Transformer blocks
- 6 query heads and 2 key/value heads
- 2,048-token context
- batch size 2 with 16 gradient-accumulation steps
- 3,000 configured optimizer steps

These are experiment defaults, not a guarantee that a Kaggle session will finish every run. Dataset size, sequence length, hardware availability, memory use and session limits affect training. Start with the notebook smoke test before full pretraining. Reduce batch size or context length if CUDA reports out-of-memory. Keep all model checkpoints together with their matching `tokenizer.json`.

## Kaggle T4 workflow

1. Open `kaggle/MASTERAI_Kaggle_T4.ipynb` in Kaggle.
2. Enable a GPU T4 accelerator and Internet access for the initial repository clone and package installation.
3. Attach a licensed UTF-8 dataset containing useful text and source code. Add Sinhala data if Sinhala responses are a goal.
4. Run the corpus audit cell. Review file types, duplicates and approximate script coverage. This audit cannot verify dataset licences.
5. Run the short smoke test first. It checks the tokenizer, model forward/backward pass, checkpoint saving and validation.
6. Set `RUN_FULL_TRAINING = True` and run the full-training cell after the smoke test passes.
7. Optionally attach a separate, carefully reviewed instruction JSONL dataset and set `SFT_JSONL` to its exact Kaggle input path.
8. Run the final chat and benchmark cells, then use Kaggle's version output to preserve the checkpoint artifacts.

The notebook writes checkpoints under `/kaggle/working/masterai-checkpoints` and SFT output under `/kaggle/working/masterai-sft`. Keep `tokenizer.json` beside each checkpoint.

## Local installation

Python 3.10+ is required. A CUDA-enabled PyTorch build is recommended for training.

~~~bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"
python -m compileall -q masterai scripts
python -m pytest -q
~~~

## Prepare and audit training data

Store training files under `data/pretrain/`. Supported extensions include plain text, Markdown, Python, JavaScript/TypeScript, Java, C/C++, Rust, Go, HTML/CSS, JSON/JSONL, YAML, TOML, SQL, shell scripts, XML, CSV and notebooks.

~~~bash
masterai-audit --data ./data/pretrain --output ./corpus-audit.json
~~~

The audit reports file counts, duplicate byte-identical files, approximate Sinhala/Latin character coverage, UTF-8 replacement characters and largest files. It does not establish licence permission, semantic quality, or actual language distribution. Remove private messages, credentials, personal records and confidential code. Keep benchmark and validation examples separate from training.

## Pretrain the base model

~~~bash
masterai-train --data ./data/pretrain --output ./checkpoints --config configs/t4.json
~~~

For a short run before committing GPU time:

~~~bash
masterai-train --data ./data/pretrain --output ./smoke-checkpoints --config configs/t4.json --max-steps 5 --max-tokens 2000000
~~~

Resume from the latest checkpoint:

~~~bash
masterai-train --data ./data/pretrain --output ./checkpoints --config configs/t4.json --resume ./checkpoints/checkpoint_latest.pt --max-steps 5000
~~~

The `--max-steps` value is the target total step count, not additional steps. If an independent validation corpus is available, pass it through `--validation-data ./data/validation`; otherwise the training stream is split into train and validation portions. Do not place held-out evaluation data inside the pretraining directory.

Checkpoints:
- `checkpoint_latest.pt` — latest resumable state
- `checkpoint_best.pt` — lowest observed validation loss
- `checkpoint_final.pt` — final state at the requested step
- `tokenizer.json` — tokenizer paired with those model weights
- `metrics.jsonl` — step, training loss, validation loss and learning rate

## Supervised instruction fine-tuning

Pretraining teaches next-token prediction; it does not automatically teach reliable instruction following. Prepare a reviewed UTF-8 JSONL file using the schemas in [docs/SFT_DATA_FORMAT.md](docs/SFT_DATA_FORMAT.md).

~~~bash
masterai-sft --checkpoint ./checkpoints/checkpoint_final.pt --data ./data/instructions.jsonl --output ./sft-checkpoints --epochs 1 --batch-size 2 --learning-rate 0.00005
~~~

The output is `checkpoint_sft_final.pt` plus the matching `tokenizer.json`. Use human-reviewed Sinhala, English, coding, mathematics and reasoning examples. Do not train on benchmark answers that will later be used to report held-out performance.

## Chat, memory and local knowledge

~~~bash
masterai-chat --checkpoint ./sft-checkpoints/checkpoint_sft_final.pt --mode chat
~~~

Modes: `chat`, `code`, `reason`.

Interactive commands:

- `/mode chat|code|reason`
- `/remember TEXT` — save an explicit fact to the current session
- `/find TEXT` — search this session's memory
- `/forget TEXT` — remove matching memory items
- `/history` — view recent session history
- `/new` — start an isolated session
- `/clear` — clear the current session's records
- `/ingest PATH` — index supported local text/code files or a directory
- `/sources` — list indexed document sources
- `/calc EXPRESSION` — calculate a basic arithmetic expression safely
- `/rate 1-5 [corrected answer]` — store feedback for manual review
- `/export-feedback` — export high-rated corrections as JSONL for human review before SFT
- `/exit`

Memory and document retrieval are local SQLite features; they do not update model weights. The lexical retrieval system is useful for finding passages in supplied files, but it is not web research and retrieved passages must be checked.

## Evaluate trained models

Next-token perplexity:

~~~bash
masterai-evaluate --checkpoint ./sft-checkpoints/checkpoint_sft_final.pt --data ./data/held-out-text
~~~

Instruction benchmark:

~~~bash
masterai-benchmark --checkpoint ./sft-checkpoints/checkpoint_sft_final.pt --data ./data/held-out-benchmark.jsonl --limit 100 --output benchmark-results.json
~~~

The benchmark JSONL must contain held-out reference answers using the supported SFT formats. Exact match and token-F1 are rough text metrics, not proof of factuality or code correctness. Maintain separate reviewed evaluations for Sinhala, English, coding, math, reasoning and safety; execute code tests in a separate sandbox rather than trusting generated code.

## Repository structure

~~~text
masterai/       Transformer, tokenizers, training, SFT, chat, memory, retrieval, evaluation
configs/        Kaggle T4 training configuration
kaggle/         Kaggle T4 notebook with smoke test and full-training steps
scripts/        corpus preparation and repository analysis helpers
tests/          model, tokenizer, memory, retrieval and tool tests
docs/           dataset format, project scope and upgrade notes
~~~

## Licence and data

The project code is released under the MIT licence. Training datasets are not bundled. Each dataset retains its own licence and terms; verify that model training is permitted before use.
