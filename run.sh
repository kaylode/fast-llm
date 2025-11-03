MODEL_NAME=$1

CUDA_VISIBLE_DEVICES=0 python benchmark_debug.py \
    --config-name $MODEL_NAME \
    wandb.mode=online \
    +model.use_gpu=0 \
    +model.use_rag=0 \
    +model.use_kv_cache=STATIC \
    +model.speculative_decoding=0 \
    +model.quantization=0 \
    +model.attention_type=sdpa \
    +model.warm_up_init=1 \
    +model.torch_compile=1 \
    +model.memory_efficient=1 \
    +model.fuse_layers=1 \
    +model.gguf=1