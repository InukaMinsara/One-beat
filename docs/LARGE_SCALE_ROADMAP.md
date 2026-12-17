# MASTERAI large-scale architecture roadmap

## Why this exists

MASTERAI's existing Kaggle T4 configuration is a small research baseline. A large assistant requires a larger learned model, far more high-quality data, longer training, distributed optimization, careful instruction tuning, and repeated evaluations. Increasing the layer count alone does not create intelligence.

This release adds explicit architecture blueprints and a parameter/resource estimator so model size decisions are measurable instead of guessed.

## Architecture profiles

Run:

~~~bash
masterai-scale --all
masterai-scale --profile 7b --json
~~~

Profiles are in `configs/scales/` and use the current dense decoder architecture:

| Profile | Approximate parameter target | Purpose |
|---|---:|---|
| T4 | ~16M | Small development/smoke tests |
| 120M | ~120M | First larger single-node research experiment |
| 360M | ~363M | Medium research model |
| 1B | ~1.08B | Large-model research target |
| 3B | ~3.06B | Multi-GPU distributed target |
| 7B | ~7.09B | Large assistant base-model target |

Exact counts are computed from the model configuration and current tied-embedding Transformer implementation. The estimator checks its formula against the actual parameter count in automated tests.

## Hardware estimate interpretation

The scale tool reports:
- FP16 inference weight storage, using 2 bytes per parameter.
- FP32 inference weight storage, using 4 bytes per parameter.
- An approximate 16-byte/parameter AdamW model-state floor for FP32 parameters, gradients and two optimizer moments.
- A rough 20 training tokens per parameter data-planning heuristic.

These figures are **not full GPU memory requirements**. Training also needs activations, attention workspaces, temporary tensors, communication buffers, and allocator headroom. Optimizer state can vary depending on precision and optimizer implementation. The 20-token heuristic is only a rough planning reference, not a quality guarantee.

## What is supported now

- The existing `MasterAIModel` can be configured with larger dimensions.
- Architecture profiles and parameter/resource estimates are available.
- The current single-device trainer remains appropriate for the Kaggle T4 research profile.
- The existing pretraining, resumable checkpoint, SFT, local memory, retrieval and benchmark pipelines remain available.

## What is not yet supported

The current trainer is single-process/single-device. The 120M–7B files are **architecture blueprints only**, not a claim that those models can be trained on Kaggle T4. Before training 1B–7B from scratch, MASTERAI needs a tested distributed trainer using parameter/optimizer sharding (for example FSDP), distributed data loading, collective validation, rank-safe checkpointing and resume, and multi-GPU integration tests. Larger runs also require a much larger licensed corpus and substantial accelerator compute.

This repository does not contain trained 120M, 360M, 1B, 3B or 7B weights. It does not currently provide frontier-scale intelligence, image understanding, PDF parsing or autonomous web access.

## Sensible development sequence

1. Validate the T4 profile end-to-end with clean multilingual data.
2. Add and test distributed sharded training on multiple GPUs.
3. Train a 120M–360M model and measure scaling against held-out Sinhala, English, coding and reasoning evaluations.
4. Improve data quality, deduplication, instruction tuning, preference data curation and safety evaluation.
5. Scale toward 1B–7B only when the dataset, multi-GPU infrastructure, checkpoint storage and training budget are available.
6. Add image/document encoders as separately trained multimodal components; text-only training does not create vision capability.

A larger parameter count is a capacity budget, not proof of ability. Report measured benchmark results for every release.
