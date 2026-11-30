import os 
for dirpath, dirnames, filenames in os.walk(os.path.dirname(__file__)):
	for filename in filenames:
		print(os.path.abspath(os.path.join(dirpath, filename)))

import json
import subprocess
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

## Adjust these when submitting to leaderboard
## During local testing, these can be overriden by setting in the .env file
from .llamafile_setup import llamafile_setup, llamafile_call
from .routing import classify_question_topic, test_classify_question_topic, classify_question_topic_new
# from .coding import test_code_execution

from .config import loadConfig
CONFIG = loadConfig()

class MyModel:
 
	def __init__(self):
		from .llamafile_setup import test_llamacall
		# env_vars = {k:v for k,v in os.environ.items()}
		# print(json.dumps(env_vars, indent=4))
		print("Starting LlamaFile setup...")
		status_code, processes = llamafile_setup(CONFIG)
		if not status_code:
			raise RuntimeError("LlamaFile server failed to start.")
		
		self.processes = processes
		print("LlamaFile server started successfully.")
		# test_code_execution(CONFIG)
		# test_classify_question_topic(CONFIG)
		test_llamacall(CONFIG)
		print("Tested LlamaFile call successfully.")
		
	def __call__(self, questions):
		print(f"Received {len(questions)} questions for inference.")
		print(questions[:10])
		original_order = {q['questionID']: idx for idx, q in enumerate(questions)}

		# Sort questions by length (longest to shortest) for better batching, keep indexes
		# ALso by lexical order to better caching
		all_questions = questions[:]

		if CONFIG.TOPIC_ROUTING:
			# classify topics first, then call llamafile_call with topic-specific prompts
			print("Using topic routing for inference.")
			all_questions = classify_question_topic_new(all_questions, config=CONFIG)
		
		if CONFIG.SORT_QUESTIONS:
			# sort by topic first, then by length
			all_questions = sorted(all_questions, key=lambda x: (x['topic'], len(x['question'].split()), x['question']))
			# all_questions = sorted(all_questions, key=lambda x: (len(x['question'].split()), x['question']))

		results = llamafile_call(
			questions=all_questions,
			config=CONFIG
		)
		if results is None:
			print("🚨 ERROR: llamafile_call returned None. Check llamafile server status and logs.")
		else:
			print(f"Completed inference for {len(results)} questions.", flush=True)
			print(results[:10], flush=True)
		
		if CONFIG.SORT_QUESTIONS:
			# restore original order
			results = sorted(results, key=lambda x: original_order[x['questionID']])

		# print(results)
		return results
	
	def __del__(self):
		print("Shutting down LlamaFile server...")
		try:
			for process in self.processes:
				process.terminate()
				process.wait(timeout=10)
			print("LlamaFile server shut down successfully.")
		except subprocess.TimeoutExpired:
			print("LlamaFile server did not shut down in time.")
		except subprocess.CalledProcessError as e:
			print(f"Error shutting down LlamaFile server: {e}")

		try:
			for process in self.processes:
				if process.poll() is None:  # still running
					process.kill()
		except Exception as e:
			print(f"Error killing LlamaFile server process: {e}")


def loadPipeline():
	return MyModel()


if __name__ == '__main__':

	pipeline = loadPipeline()

	questions = [{'questionID': 123, 'question': 'what is the capital of Ireland?'}, 
				 {'questionID': 456, 'question': 'what is the capital of Italy?'}]

	answers = pipeline(questions)

	print(answers)