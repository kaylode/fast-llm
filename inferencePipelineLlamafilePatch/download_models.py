from transformers import AutoTokenizer, AutoModelForCausalLM

model_names = ["google/gemma-3-4b-it"]
cache_dir = "/app/models"
print("Preparing downloaded models...")

yn = input("Are you sure you want to download the models? It will be saved to /app/models [y/n] (default n): ")
if yn.lower() != 'y':
    print("Aborting model download.")
    exit(0)

for model_name in model_names:
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="cpu", cache_dir=cache_dir)