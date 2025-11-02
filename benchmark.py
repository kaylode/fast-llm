import os
import time
import json

from inferencePipeline import loadPipeline
from fastllm_evaluation.metrics import MetricEvaluation
from fastllm_evaluation.dataloader import load_benchmark_questions
from fastllm_evaluation.utilities import seed_everything

def run_evaluation():
    # Load the inference pipeline 

    os.environ['MODEL_NAME'] = 'google/gemma-3-4b-it'
    os.environ['MODEL_CACHE_DIR'] = 'models'
    os.environ['MAX_NEW_TOKENS'] = '100'

    print("Loading pipeline")
    pipeline = loadPipeline()

    seed = 42
    seed_everything(seed)
    questions = load_benchmark_questions()

    print(f"Number of questions loaded: {len(questions)}")
    print("Start inferencing")
    # Start 
    start_time = time.perf_counter() 
    answers = pipeline(questions)
    elapsed_time = time.perf_counter()- start_time

    questions_answers_pairs = []
    for q, a in zip(questions, answers):
        questions_answers_pairs.append({
            'questionID': q['questionID'],
            'question': q['question'],
            'ground_truth': q.get('ground_truth', q.get('answer', '')),
            'answer': a['answer'],
            'tokens_per_second': a['tokens_per_second']
        })

    print(questions_answers_pairs)
    print(f'Total inference time: {elapsed_time:.2f} seconds')

    evaluator = MetricEvaluation(
        judge_model_name="localhost",
        judge_model_kwargs=dict(
            batch_size=128,  # localhost only
            model_cache_dir="models",
            temperature= 1.0,
            max_new_tokens= 256
        )
    )
    results = evaluator(questions_answers_pairs)

    results['num_samples'] = len(questions_answers_pairs)
    results['execution_time'] = elapsed_time
    results['execution_time_per_sample'] = elapsed_time / len(questions_answers_pairs)
    results['avg_tokens_per_second'] = sum([item['tokens_per_second'] for item in answers if item['tokens_per_second'] is not None]) / (len([item for item in answers if item['tokens_per_second'] is not None]) + 1e-8)
    results['num_generated_tokens'] = sum([item['num_generated_tokens'] for item in answers if item['num_generated_tokens'] is not None])
    results['avg_num_generated_tokens_per_sample'] = sum([item['num_generated_tokens'] for item in answers if item['num_generated_tokens'] is not None]) / (len([item for item in answers if item['num_generated_tokens'] is not None]) + 1e-8)

    json.dump(results, open('benchmark_results.json', 'w'), indent=4)
    print(json.dumps(results, indent=4))

if __name__ == '__main__':
    run_evaluation()