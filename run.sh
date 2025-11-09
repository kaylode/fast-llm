MODEL_NAME=gemma3_1b

python benchmark.py \
    --config-name $MODEL_NAME \
    wandb.mode=online \
    +model.gguf=0 \
    +model.batch_size=128 \
    +model.use_gpu=1 \
    +mode.gguf_q=0 \
    +model.gguf_file=0 \
    +model.use_kv_cache=DYNAMIC \
    +model.quantization=0 \
    +model.attention_type=0 \
    +model.warm_up_init=1 \
    +model.torch_compile=1 \
    +model.memory_efficient=1 \
    +model.fuse_layers=0 \
    +model.speculative_decoding=0 \
    +model.assistant_model_name=Qwen/Qwen3-1.7B #google/gemma-3-270m-it  #Qwen/Qwen3-1.7B # 

# python benchmark.py \
#     +model.gguf=1 \
#     +model.batch_size=2048 \
#     +model.n_proc=16 \
#     +model.ctx_size=8096 \
#     +model.gguf_q=f16
  