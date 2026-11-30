# Dataset sources and licensing status

The files in `data/` were collected from public sources or built by the team during
the competition. **Before any public release, check each source's licence.** Files
marked *unverified* must not be published until that check is done.

## Files committed here

| Path | What it is | Origin | Licence status |
|---|---|---|---|
| `final/qualification/questions_*.csv`, `final/questions_*.csv` | Dev question sets built for round 1 (dated 01–08 Nov); the second set duplicates the first | Team-built from the sources below | unverified (derived) |
| `final/questions_1611.csv` | Dev question set dated 16 Nov | Team-built | unverified (derived) |
| `final/pre_final_benchmark/sampled_*_data.csv` | Per-topic samples (math, geography, history, science, general, Chinese) used before the final | Team-built | unverified (derived) |
| `final/samples/questions_{100,500}s_2211_<seed>.csv` | 100- and 500-question samples with fixed seeds, made 22 Nov | Team-built | unverified (derived) |
| `all_questions.csv` (22 MB) | Pooled question set | Team-built | unverified (derived) |
| `sample/sample_questions.xlsx`, `sample/sample_data.csv` | Competition-provided sample questions | Organiser (Huawei) | **check competition terms** |
| `geography/geographydata_100000_expanded.csv` | Geography Q&A | Kaggle `haradibots/geography-question-answer-data-100000-expanded-csv` | unverified |
| `sat_history/sat_world_and_us_history.csv` | SAT history Q&A | Kaggle `trainingdatapro/sat-history-questions-and-answers` | unverified |
| `simpleqa/simpleqa_verified.csv` | SimpleQA Verified | HF `google/simpleqa-verified` | unverified |
| `llm-science/{train,test,sample_submission}.csv` | Kaggle LLM Science Exam | Kaggle competition data | **competition data, likely not redistributable** |
| `wikidump/download.sh` | Script only; downloads a Wikipedia dump | Wikipedia (CC BY-SA) | script is fine |

## Loaded at run time from the Hugging Face Hub (not committed)

`evaluation/fastllm_evaluation/dataloader/load_data.py` also downloads:
`cais/mmlu`, `datafreak/Math-algebra`, `nielsprovos/world-history-1500-qa`,
`vincentkoc/tiny_qa_benchmark`, `GeoGPT-Research-Project/GeoRAG-QA`, `akariasai/PopQA`,
`squad`, `MuskumPillerum/General-Knowledge`, `cmrc2018`, `YeungNLP/firefly-train-1.1M`,
`OpenStellarTeam/Chinese-SimpleQA`.

To download them (from the snapshot's original layout):

```
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 PYTHONPATH=evaluation python evaluation/fastllm_evaluation/dataloader/load_data.py
```
