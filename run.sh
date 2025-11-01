# PYTHONPATH=. python fastllm_evaluation/run.py

MODEL_NAME=qwen3_4b #qwen3_4b #gemma3_4b

PYTHONPATH=. python fastllm_evaluation/run.py \
    --config-name $MODEL_NAME \
   --wandb.mode offline
# tar czf submission.tar.gz inferencePipeline