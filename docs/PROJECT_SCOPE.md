# Project scope and capability claims

## What this release is

This release is a codebase for training and testing a randomly initialized causal language model. It is designed as a foundation for experiments, not as a claim that a small checkpoint already has broad expert knowledge.

## What it is not

- It is not DeepSeek, ChatGPT, or a model at comparable capability.
- It does not contain pretrained weights or secretly download another model.
- It does not become multilingual merely because the tokenizer accepts all Unicode. The model must learn each language from suitable training data.
- It does not autonomously rewrite or train itself. The feedback module stores human corrections for curation and later training.
- The code-analysis utility performs deterministic source inventory and Python syntax checks; semantic code review depends on a trained model and must be independently evaluated.

## Development path

1. Validate the training pipeline on a small corpus and verify that training loss falls.
2. Build properly licensed, deduplicated, multilingual text and code datasets with explicit train/validation separation.
3. Add byte-level language and code benchmarks, then consider a more compact tokenizer trained only on the approved corpus.
4. Profile T4 memory and throughput; tune sequence length, batch size, precision and gradient accumulation.
5. Add supervised instruction data and preference evaluation only after base pretraining is stable.
6. Track every checkpoint with its data manifest, configuration, training steps and benchmark results.

## Reproducibility and data safety

Do not train on private conversations, credentials, secrets, personal records or data whose terms do not allow model training. Keep validation data out of the training split. Compare checkpoints against a fixed held-out benchmark to avoid confusing memorization with generalization.
