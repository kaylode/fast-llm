# Architecture

## How a run flows

```mermaid
flowchart LR
    cfg["configs/experiments/*.yaml<br/>(validated: fastllm.experiment)"] -->|fastllm run| bench
    cli["fastllm benchmark<br/>--pipeline ..."] --> bench
    subgraph bench["benchmark process"]
        data["data.load_data<br/>question files → unique IDs"] --> pipe
        pipe["pipelines registry<br/>loadPipeline()(questions)"] --> preds[(predictions.jsonl)]
        preds --> eval["evaluation.MetricEvaluation"]
    end
    eval --> art[("results/&lt;run&gt;/<br/>config · environment · predictions<br/>judgments · metrics")]
    art -->|fastllm run → evaluate, one process per judge| judged[("results/&lt;run&gt;-judged-&lt;judge&gt;/")]
```

- **One interface for every pipeline:** a list of `{questionID, question}` in, and a
  list of `{questionID, answer, num_output_tokens, topic?, ...}` out. This is the
  competition's `loadPipeline()` contract, kept as is.
- **Judges run in their own process** (`fastllm evaluate`), so they start with a free GPU,
  and can use a different Python environment from the one that ran inference.
- **Every run directory is self-contained:**
  - what ran (`config.json`, plus `experiment.yaml` for runs started from a config);
  - where it ran (`environment.json`: git commit, packages, usable CPUs, load average, GPUs);
  - what came out, and how it scored.

## Pipelines

```mermaid
flowchart TB
    q[questions] --> route{"routing<br/>label (as submitted) | llm"}
    route -->|math / algebra| tool{"Python math tool?<br/>(opt-in: --allow-code-exec)"}
    route -->|geography, history, chinese, general| prompt[topic prompt]
    tool -->|code runs and prints| choice["answer_format.match_choice<br/>value → 'B. 93'"]
    tool -->|fails / no single option| prompt
    choice --> ans[answers]
    prompt --> gen
    subgraph gen[generation backend]
        r1["round1-llamafile<br/>2 llamafile servers × 3 slots, CPU<br/>Qwen3-4B Q5_K_M"]
        r2["round2-vllm<br/>vLLM offline engine, GPU<br/>Qwen3-4B Q4_K_M, fp8 KV, prefix cache"]
        hf["hf-baseline<br/>transformers.generate (batched)"]
    end
    gen --> ans
```

| | round1-llamafile | round2-vllm | hf-baseline |
|---|---|---|---|
| Hardware | CPU | GPU | CPU or GPU |
| Model format | GGUF Q5_K_M in a `.llamafile` | GGUF Q4_K_M | HF checkpoint (optional bnb/GGUF) |
| Batching | 2 servers × 3 slots, continuous batching | vLLM continuous batching, batches of 32 per topic | static batches of 32 |
| Routing | label (submitted) / llm | label (submitted) / llm | none |
| Python math tool | on (submitted) | off (submitted) / on | — |
| Token counts | llama.cpp `usage.completion_tokens` | `len(output.token_ids)` | generated tokens up to EOS |

Shared pieces live in `pipelines/common/`:
- `gguf_export`: HF checkpoint → f32 GGUF → quantised;
- `llamafile_bin`: locate the llamafile tools, launch APE binaries through `sh`, build the `.llamafile`;
- `llamacpp_client`: chat requests to the llamafile servers;
- a vendored copy of llama.cpp's converter (`convert_hf_to_gguf`, `gguf_vendored`).

## Evaluation

```mermaid
flowchart LR
    p[predictions] --> align["alignment<br/>match by questionID;<br/>count missing / duplicate / unknown / failed"]
    align --> score{judge?}
    score -->|none| rule["exact match +<br/>math-verify grading"]
    score -->|sglang| sg["SGLang structured judge<br/>(constrained choices → JSON verdict)"]
    score -->|hf:model| hfj[HF judge prompt]
    rule & sg & hfj --> report["accuracy, per dataset / topic / type"]
    align --> tok["tokens<br/>tokens/s only from real counts"]
    align --> routing["routing accuracy<br/>(llm-routed answers only)"]
```

**Design rules:**
- **No silent misalignment.** Every prediction is matched to its question by ID, and problems are counted, never zipped over.
- **Token throughput only from real token counts.** Word counts are reported separately, under their own name.
- **Model-written code only with explicit opt-in**, in a resource-limited subprocess (`tools/python_exec`).
- **Nothing secret in run metadata.** Environment variables are recorded from an allowlist only.

## Where things are

| Path | What |
|---|---|
| `src/fastllm/cli.py`, `benchmark.py`, `experiment.py` | commands, run loop, experiment configs |
| `src/fastllm/pipelines/` | the three pipelines and their shared pieces |
| `src/fastllm/evaluation/` | alignment, metrics, judges, token accounting, tracking |
| `src/fastllm/tools/` | Python execution and multiple-choice matching |
| `configs/experiments/` | one YAML file per experiment |
| `docker/` | one image per round |
| `docs/experiments/` | write-ups of measured results |
