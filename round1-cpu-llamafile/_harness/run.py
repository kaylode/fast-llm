from inferencePipeline import loadPipeline
import time

questions = [
    {'questionID': 1, 'question': 'Explain the theory of relativity in simple terms.'},
    {'questionID': 2, 'question': 'What are the main differences between Python and Java?'},
    {'questionID': 3, 'question': 'How does photosynthesis work in plants?'},
    {'questionID': 4, 'question': 'What is the significance of the Mona Lisa painting?'},
]

pipeline = loadPipeline()
start_time = time.perf_counter()
# Run the inference pipeline
answers = pipeline(questions)
# Elapsed time
elapsed_time = time.perf_counter() - start_time


print(answers)
print(f"Elasped time: {elapsed_time} seconds")