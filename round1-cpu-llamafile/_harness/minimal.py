import time
from inferencePipeline import loadPipeline, loadConfig
from fastllm_evaluation.dataloader import load_questions_from_file
from fastllm_evaluation.utilities import seed_everything, get_env_var, calculate_total_output_tokens

def run_evaluation():
    
    # Load the inference pipeline 
    seed_everything(get_env_var('SEED', '42', int))

    # Load configuration
    config = loadConfig()
    questions = load_questions_from_file(config.datasets)
    print(f"Number of questions loaded: {len(questions)}")

    # Load pipeline
    print("Loading pipeline")
    pipeline = loadPipeline()

    print("Start inferencing")
    start_time = time.perf_counter()
    answers = pipeline(questions)
    elapsed_time = time.perf_counter()- start_time
    print(f'Total inference time: {elapsed_time:.2f} seconds')

    total_output_tokens = calculate_total_output_tokens(answers)
    print(f"Total output tokens: {total_output_tokens}")

    print("Throughput (tokens/sec): ", total_output_tokens/elapsed_time)


if __name__ == '__main__':
    run_evaluation()