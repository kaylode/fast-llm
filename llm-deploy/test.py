import sglang as sgl
import random

port = 30000

print(f"Server started on http://0.0.0.0:{port}")

sgl.set_default_backend(sgl.RuntimeEndpoint(f"http://localhost:{port}"))

@sgl.function
def sgl_output(s, prompt):
    generation_config = {
        "temperature": 0,
        "max_tokens": 5000,
    }
    s += "You are an geography expert. Given the country names, provide their capital cities.\n"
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


    # Step 1: Define a list of 100 countries
    countries = [
        "United States", "Canada", "Mexico", "Brazil", "Argentina", "Chile", "Colombia", "Peru",
        "Venezuela", "Ecuador", "Bolivia", "Paraguay", "Uruguay", "United Kingdom", "Ireland",
        "France", "Germany", "Spain", "Italy", "Portugal", "Netherlands", "Belgium", "Switzerland",
        "Austria", "Poland", "Czech Republic", "Hungary", "Greece", "Turkey", "Russia", "Ukraine",
        "Norway", "Sweden", "Finland", "Denmark", "Iceland", "Estonia", "Latvia", "Lithuania",
        "Romania", "Bulgaria", "Serbia", "Croatia", "Slovenia", "Slovakia", "Bosnia and Herzegovina",
        "Montenegro", "Albania", "North Macedonia", "Kosovo", "Morocco", "Algeria", "Tunisia",
        "Egypt", "South Africa", "Nigeria", "Kenya", "Ethiopia", "Ghana", "Uganda", "Tanzania",
        "China", "Japan", "South Korea", "India", "Pakistan", "Bangladesh", "Sri Lanka", "Nepal",
        "Myanmar", "Thailand", "Vietnam", "Malaysia", "Singapore", "Indonesia", "Philippines",
        "Cambodia", "Laos", "Australia", "New Zealand", "Saudi Arabia", "United Arab Emirates",
        "Qatar", "Kuwait", "Oman", "Bahrain", "Iran", "Iraq", "Israel", "Palestine", "Jordan",
        "Lebanon", "Syria", "Kazakhstan", "Uzbekistan", "Azerbaijan", "Georgia", "Armenia", "Mongolia",
        "Madagascar", "Zambia", "Zimbabwe", "Sudan"
    ]

    # Step 2: Generate all combinations of size K = 100
    
    num_samples = 100   # how many random subsets you want
    K = 50              # size of each subset (e.g., 10 out of 100)

    batch = []
    for _ in range(num_samples):
        comb = random.sample(countries, K)
        batch.append(', '.join(comb))


    outputs = run_batch(batch)
    for prompt, output in zip(batch, outputs):
        print(f"Prompt: {prompt}\nOutput: {output}\n")
    
