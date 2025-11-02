MODEL_NAME=$1

CUDA_VISIBLE_DEVICES=0 python run_local.py \
    --config-name $MODEL_NAME \
    wandb.mode=online \
    +model.use_gpu=1 \
    +model.use_rag=0 \
    +model.use_kv_cache=1 \
    +model.speculative_decoding=1 \
    +model.quantization=0 \
    +model.use_flash_attention=0