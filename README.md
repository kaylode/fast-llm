# Huawei Hackathon 2026

The competition ends at 23:59 IST (Irish Standard Time) on Friday, November 7th

## Problem

Your objective is to create an efficient Large Language Model (LLM) inference pipeline for single-round question answering. Therefore, the pipeline does not need to retain any conversational history. Common LLM inference optimization techniques include: 
• Context and Orchestration- RAG, knowledge graphs, tools (e.g. calculators), prompt engineering, etc. 
• Deployment and Serving- specialized accelerators, asynchronous serving, prefix and response caching, etc. 
• Model Design- quantization, pruning, optimized attention mechanisms, token fusion, model merging, low-rank factorization, etc. 
• The proposed solution will be assessed against the following performance metrics: 
- Accuracy through an LLM-as-a-Judge (60%)
- End-to-End Latency (40%)

## Allowed Models
- embeddinggemma-300m            
- gemma-3-1b-it                  
- Qwen3-0.6B
- gemma-3-270m-it                
- Qwen3-1.7B
- gemma-3-4b-it                  
- Qwen3-4B
- Qwen3-Embedding-0.6B


## Data
You will leverage the available computational resources to implement a pipeline that can answer single-round questions on three subjects: algebra, geography, and history. Please ensure each answer is no longer than 5000 characters.

## Submission
- You will submit a single “zip” file that contains an “inferencePipeline” folder.
- we will test your submission using a “run.py” script that imports a “loadPipeline” function from your “inferencePipeline” folder. This function should load your pipeline and return a callable. The returned callable must accept a list of questions as input and produce a list of answers in the formats specified
- The maximum submission file size is 1 GB


- Directory
│   main
└─── inferencePipeline
    │ requirements.txt 
    │ ...
    │ run.py

## Hardware Specification

- CPU AMDx86_64, 16 cores 
- Memory 128 GB
- DDR4 
- OS Linux
- Python 3.12


## Resources:

#### Datasets
- https://www.kaggle.com/competitions/kaggle-llm-science-exam/overview
- https://portal-techarena-ireland.hackathon.com/leaderboard.html
- https://platform-techarena-ireland.hackathon.com/#/teams
- https://huggingface.co/datasets/vincentkoc/tiny_qa_benchmark
- https://huggingface.co/datasets/GeoGPT-Research-Project/GeoRAG-QA

#### KV Cache
- https://huggingface.co/docs/transformers/en/kv_cache

#### GGUF
- https://huggingface.co/docs/hub/en/gguf
- https://github.com/ggml-org/llama.cpp/tree/master

- What you could do is train a model using the Hugging Face tooling (PEFT, TRL, Transformers) and then export your model to the GGUF format: llama.cpp/convert-hf-to-gguf.py at master · ggerganov/llama.cpp · GitHub. You can then run your quantized model on CPU.

#### Quantization
- https://huggingface.co/docs/transformers/v4.41.2/en//quantization