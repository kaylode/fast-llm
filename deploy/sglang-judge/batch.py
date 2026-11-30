import os
import sglang as sgl

port = int(os.getenv("LLM_PORT", 30000))
host = os.getenv("LLM_HOST", "localhost")
print(f"Server started on http://{host}:{port}")

sgl.set_default_backend(sgl.RuntimeEndpoint(f"http://{host}:{port}"))

@sgl.function
def sgl_output(s, prompt):
    generation_config = {
        "temperature": 0,
        "max_tokens": 32,
    }
    s += "You are an geography expert. Given the country name, provide its capital city.\n"
    s += prompt + " \nanswer: " + sgl.gen("output", temperature=generation_config.get("temperature", 0), max_tokens=generation_config.get("max_tokens", 32))

def run_batch(prompts):
    states = sgl_output.run_batch(
        [
            {"prompt": p} for p in prompts
        ],
        progress_bar=True,
    )
    return [state['output'].strip() if 'output' in state else '' for state in states]

if __name__ == "__main__":
    sample_prompts = [
        "Country: France",
        "Country: Germany",
        "Country: Italy",
        "Country: Spain",
        "Country: Portugal",
    ]
    outputs = run_batch(sample_prompts)
    for prompt, output in zip(sample_prompts, outputs):
        print(f"Prompt: {prompt}\nOutput: {output}\n")
    