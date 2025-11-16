# Data

We sampled the questions from these source to build our local development set

Math:
- `cais/mmlu`: `[elementary_mathematics','high_school_mathematics]`
- `datafreak/Math-algebra`

Geography:
- `cais/mmlu`: `high_school_geography`
- `https://www.kaggle.com/datasets/haradibots/geography-question-answer-data-100000-expanded-csv`
- `https://huggingface.co/datasets/google/simpleqa-verified`: `[Geography]`
- `cais/mmlu`: `[high_school_geography]`

History:
- `nielsprovos/world-history-1500-qa`
- `https://huggingface.co/datasets/google/simpleqa-verified`: `[History]`
- `https://www.kaggle.com/datasets/trainingdatapro/sat-history-questions-and-answers`
- `cais/mmlu`: `['high_school_european_history', 'prehistory']`

## Download data

```
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 PYTHONPATH=. python fastllm_evaluation/dataloader/load_data.py
```