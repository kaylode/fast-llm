import time
from inferencePipelineVLLM import loadPipeline, loadConfig
import pandas as pd
import json

def run_evaluation():
    
    df = pd.read_csv('data/final/questions_1611.csv')
    # Load the inference pipeline 
    questions = df.to_dict(orient='records')

    # Load configuration
    print(f"Number of questions loaded: {len(questions)}")

    # Load pipeline
    print("Loading pipeline")
    pipeline = loadPipeline()

    print("Start inferencing")
    start_time = time.perf_counter()
    answers = pipeline(questions)
    elapsed_time = time.perf_counter()- start_time
    print(f'Total inference time: {elapsed_time:.2f} seconds')

    total_output_tokens = sum([len(ans['answer'].split()) for ans in answers])
    print(f"Total output tokens: {total_output_tokens}")

    print("Throughput (tokens/sec): ", total_output_tokens/elapsed_time)

    json.dump(answers, open('vllm_answers_topic_routing.json', 'w'), indent=4)


if __name__ == '__main__':
    run_evaluation()