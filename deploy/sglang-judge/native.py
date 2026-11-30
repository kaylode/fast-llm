import os
import requests

# Initialize OpenAI-like client
port = int(os.getenv("LLM_PORT", 30000))
host = os.getenv("LLM_HOST", "localhost")

response = requests.post(
    f"http://{host}:{port}/generate",
    json={
        "text": "The capital of France is",
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 32,
        },
    },
)

print(response.json())