# Dataset sources and licensing status

Licences as declared on Hugging Face / Kaggle (checked 2026-11-30).

**The public repository includes only redistributable data:**
- `public/fastllm-bench-100.csv`, the default benchmark (MIT / Apache-2.0 sources; see
  [public/README.md](public/README.md));
- `simpleqa/simpleqa_verified.csv` (MIT);
- `wikidump/download.sh` (a script only).

The other files below were used during the competition and are kept in the team's private
archive, because their sources are non-commercial, no-derivatives, unlicensed or
competition-only. The loaders in `src/fastllm/data/load_data.py` can rebuild most of the pool
from the original sources, under each source's own terms.

## Files used during the competition

| Path | What it is | Origin | Licence | Publishable? |
|---|---|---|---|---|
| `sample/sample_data.csv` | 29 multiple-choice science questions | Kaggle *LLM Science Exam* | Kaggle competition rules | **No** |
| `llm-science/*.csv` | Kaggle *LLM Science Exam* | Kaggle competition | Kaggle competition rules | **No** |
| `sat_history/sat_world_and_us_history.csv` | SAT history Q&A | Kaggle `trainingdatapro/sat-history-questions-and-answers` | CC BY-NC-ND 4.0 | **No derivatives**; verbatim non-commercial redistribution only, with attribution |
| `geography/geographydata_100000_expanded.csv` | Geography Q&A | Kaggle `haradibots/geography-question-answer-data-100000-expanded-csv` | none declared | **No** (unknown) |
| `simpleqa/simpleqa_verified.csv` | SimpleQA Verified | HF `google/simpleqa-verified` | MIT | Yes, with notice |
| `final/pre_final_benchmark/sampled_chinese_data.csv` | Chinese QA sample (**questions without their passages**: CMRC is reading comprehension, so many are unanswerable as stored; every pipeline scores 0.10–0.21) | CMRC 2018 (`hfl/cmrc2018`) | CC BY-SA 4.0 | Yes, with attribution, under CC BY-SA |
| `final/pre_final_benchmark/sampled_*` (others), `final/questions_*.csv`, `final/qualification/*` | Team-built dev sets | mix incl. SAT history, Kaggle geography, LLM Science Exam, Math-algebra | most restrictive of the mix | **No** |
| `final/samples/*`, `all_questions.csv` | Team-built pools/samples | mix incl. GeoRAG-QA (NC), PopQA, General-Knowledge (no licence), SAT history (ND) | most restrictive of the mix | **No** |
| `wikidump/download.sh` | Script only | Wikipedia (CC BY-SA) | — | Yes |

## Loaded at run time from the Hugging Face Hub (not committed)

| Dataset | Declared licence |
|---|---|
| `cais/mmlu` | MIT |
| `google/simpleqa-verified` | MIT |
| `vincentkoc/tiny_qa_benchmark` | Apache-2.0 |
| `nielsprovos/world-history-1500-qa` | CC BY-SA 4.0 |
| `squad` (`rajpurkar/squad`) | CC BY-SA 4.0 |
| `cmrc2018` (`hfl/cmrc2018`) | CC BY-SA 4.0 |
| `GeoGPT-Research-Project/GeoRAG-QA` | CC BY-NC 4.0 |
| `OpenStellarTeam/Chinese-SimpleQA` | CC BY-NC-SA 4.0 |
| `datafreak/Math-algebra`, `akariasai/PopQA`, `MuskumPillerum/General-Knowledge`, `YeungNLP/firefly-train-1.1M` | none declared on HF |

The loaders in `src/fastllm/data/load_data.py` download these on demand
(`uv run --extra datasets python -c "from fastllm.data import load_questions; load_questions('all')"`),
so users fetch them under each source's own terms.
