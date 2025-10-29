from inferencePipeline import loadPipeline
from dataloader import load_questions
import os
import time
import json
from metrics import MetricEvaluation
from utilities import seed_everything

from dotenv import load_dotenv
load_dotenv()

if __name__ == '__main__':
    seed_everything(int(os.environ.get('SEED', 42)))

    # Load the inference pipeline 
    print("Loading pipeline")

    pipeline = loadPipeline()
    dataset_name = os.environ.get('DATASET', 'sample')
    questions = load_questions(dataset_name)

    print("Start inferencing")
    # Start 
    start_time = time.perf_counter() 
    answers = pipeline(questions)
    elapsed_time = time.perf_counter()- start_time

    result_folder = os.environ.get('RESULT_FOLDER', 'outputs')
    os.makedirs(result_folder, exist_ok=True)

    questions_answers_pairs = []
    for q, a in zip(questions, answers):
        questions_answers_pairs.append({
            'questionID': q['questionID'],
            'question': q['question'],
            'ground_truth': q.get('ground_truth', q.get('answer', '')),
            'answer': a['answer'],
        })

    # json.dump(questions_answers_pairs, open(f'{result_folder}/inference_output.json', 'w'), indent=4)

    print(len(questions_answers_pairs))
    print(questions_answers_pairs)
    print(f'Total inference time: {elapsed_time:.2f} seconds')

    evaluator = MetricEvaluation()
    results = evaluator(questions_answers_pairs)

    results['execution_time'] = elapsed_time
    json.dump(results, open(f'{result_folder}/metrics_output.json', 'w'), indent=4)
    print("Evaluation Results:")
    print(results)