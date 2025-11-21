from unsloth import FastModel
import torch
max_seq_length = 2048

model, tokenizer = FastModel.from_pretrained(
    model_name = "/home/nhtlong/fast-llm-llamafile/llm-sft/gemma-3-finetune",
    max_seq_length = max_seq_length, # Choose any for long context!
    load_in_4bit = False,  # 4 bit quantization to reduce memory
    load_in_8bit = False, # [NEW!] A bit more accurate, uses 2x memory
    full_finetuning = False, # [NEW!] We have full finetuning now!
    # token = "hf_...", # use one if using gated models
)



 # Change to True to save to GGUF
model.save_pretrained_gguf(
    "gemma-3-finetune",
    tokenizer,
    quantization_method = "F16", # For now only Q8_0, BF16, F16 supported
)