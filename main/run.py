# from inferencePipeline import loadPipeline
from test import loadPipeline
from load_data import load_questions
import time
import json

if __name__ == '__main__':
    # Load the inference pipeline 
    print("Loading pipeline")
    pipeline = loadPipeline()
    questions = load_questions('georag_qa')

    print("Start inferencing")
    # Start 
    start_time = time.perf_counter() 
    answers = pipeline(questions)
    elapsed_time = time.perf_counter()- start_time

    json.dump(answers, open('inference_output.json', 'w'), indent=4)

    print(len(answers))
    print(answers)
    print(f'Total inference time: {elapsed_time:.2f} seconds')