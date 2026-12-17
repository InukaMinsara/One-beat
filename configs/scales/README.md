# Architecture blueprints

These JSON files define model dimensions only. They are for scale estimation and future distributed training work. They are not Kaggle T4 run configurations and should not be passed to the current single-device trainer as if they were safe.

Use `masterai-scale --all` to estimate parameter counts and basic memory/data requirements.

- `120m.json`: approximately 120M parameters.
- `360m.json`: approximately 363M parameters.
- `1b.json`: approximately 1.08B parameters.
- `3b.json`: approximately 3.06B parameters.
- `7b.json`: approximately 7.09B parameters.

The existing `configs/t4.json` remains the only supported Kaggle T4 training preset.
