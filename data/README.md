# Data

- **`public/fastllm-bench-100.csv`** is the default benchmark: 100 questions from MIT- and
  Apache-licensed sources. See [public/README.md](public/README.md).
- **[SOURCES.md](SOURCES.md)** lists every dataset we used during the competition, its
  origin and its licence.

Rebuild the default benchmark (deterministic):

```bash
uv run --with datasets python scripts/build_public_benchmark.py
```

Rebuild the larger question pool from its public sources (each under its own terms; some
sources must be downloaded from Kaggle by hand first):

```bash
uv run --extra datasets python -c "from fastllm.data import load_questions; print(len(load_questions('all')))"
```

Point `FASTLLM_DATA_DIR` at another directory to use your own question files (CSV or XLSX
with `question` and `answer` columns, optionally `topic` / `subject`).
