from inferencePipeline import loadPipeline
import time

questions = [{'questionID': 123, 'question': 'what is the capital of Ireland?'}, 
                {'questionID': 456, 'question': 'what is the capital of Italy?'}]

pipeline = loadPipeline()
start_time = time.perf_counter()
# Run the inference pipeline
answers = pipeline(questions)

# Elapsed time
elapsed_time = time.perf_counter() - start_time

print(answers)