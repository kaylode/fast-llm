MODEL_NAME=gemma3_4b

python benchmark.py \
    --config-name $MODEL_NAME \
    wandb.mode=online \
    +model.gguf=1
    # +model.use_gpu=0 \
    # +model.use_rag=0 \
    # +model.use_kv_cache=DYNAMIC \
    # +model.quantization=0 \
    # +model.attention_type=0 \
    # +model.warm_up_init=0 \
    # +model.torch_compile=0 \
    # +model.memory_efficient=0 \
    # +model.fuse_layers=0 \
    # +model.speculative_decoding=0 \
    # +model.batch_size=16 \
    # +model.assistant_model_name=Qwen/Qwen3-1.7B #google/gemma-3-270m-it  #Qwen/Qwen3-1.7B # 