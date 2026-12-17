# MASTERAI supervised fine-tuning data

The SFT stage teaches the model how to respond to instructions after base pretraining. Store examples as UTF-8 JSON Lines: one JSON object per line. The project trains only on the assistant target; the prompt tokens are masked from the loss.

## Supported formats

### Prompt and completion

~~~json
{"task":"chat","prompt":"Explain what a variable is.","completion":"A variable is a named place to store a value."}
{"task":"code","prompt":"Write a Python function that adds two numbers.","completion":"def add(a, b):\n    return a + b"}
{"task":"reason","prompt":"A book costs 500 and is discounted by 20%. What is the new price?","completion":"The discount is 500 × 0.20 = 100. The new price is 500 − 100 = 400."}
~~~

### Instruction, input and output

~~~json
{"task":"code","instruction":"Fix the function.","input":"def add(a, b): return a - b","output":"def add(a, b):\n    return a + b"}
~~~

### Chat messages

~~~json
{"messages":[{"role":"system","content":"You are a concise assistant."},{"role":"user","content":"What is Python?"},{"role":"assistant","content":"Python is a general-purpose programming language."}]}
~~~

## Data quality requirements

- Use data whose licence and terms permit model training.
- Do not include private messages, credentials, API keys, personal records or confidential source code.
- Remove duplicate and near-duplicate examples.
- Keep a separate, held-out evaluation file that is never used for training.
- Review factual, mathematical and code answers before use.
- Include realistic Sinhala and other target-language examples written by fluent reviewers; an all-English corpus cannot teach reliable Sinhala conversation.
- Coding examples should include requirements, edge cases, explanations, tests and bug-fixing examples, not only code snippets.
- Reasoning examples should show concise, verifiable solution explanations rather than unsupported answers.

## Suggested initial balance

Start with a balanced, curated mixture rather than maximizing raw record count: conversational instruction following, multilingual responses, programming/code review, mathematics and reasoning, plus safety and refusal examples relevant to the application. Measure each task separately on held-out examples and adjust the mixture based on observed weaknesses.

Keep the instruction dataset separate from base pretraining. When it sits below the pretraining corpus directory, pass it to the base training command with `--exclude ./path/to/instructions.jsonl`. The Kaggle notebook handles the configured SFT path automatically.

## Run SFT

~~~bash
python -m masterai.sft \
  --checkpoint ./checkpoints/checkpoint_final.pt \
  --data ./data/instructions.jsonl \
  --output ./sft-checkpoints \
  --epochs 1 \
  --batch-size 2 \
  --learning-rate 0.00005
~~~

The output checkpoint_sft_final.pt is selected by lowest validation loss. Keep the matching tokenizer.json beside it. This SFT stage improves instruction-following only to the extent that the base model and curated training data support it; validation loss alone does not prove broad ability.
