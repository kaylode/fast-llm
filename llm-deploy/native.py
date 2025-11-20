import requests

# Initialize OpenAI-like client
port = 30000
host = "g128"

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
