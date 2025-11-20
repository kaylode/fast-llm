import os
import json
import subprocess
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

## Adjust these when submitting to leaderboard
## During local testing, these can be overriden by setting in the .env file
from .llamafile_setup import llamafile_setup, llamafile_test, llamafile_test2, llamafile_call
from .routing import classify_question_topic, test_classify_question_topic
from .coding import test_code_execution

os.environ['SRC_CACHE_DIR'] = os.environ.get('SRC_CACHE_DIR', r'/app/src')
os.environ['MODEL_CACHE_DIR'] = os.environ.get('MODEL_CACHE_DIR', r'/app/models')
os.environ['DEV'] = os.environ.get('DEV', '0')
os.environ['MODEL_NAME'] = os.environ.get('MODEL_NAME', 'google/gemma-3-4b-it')

os.environp['USE_KV_CACHE'] = os.environ.get('USE_KV_CACHE', '0')
os.environ['N_WORKERS'] = os.environ.get('N_WORKERS', '16')
os.environ['USE_FLASH_ATTENTION'] = os.environ.get('USE_FLASH_ATTENTION', '0')
os.environ['MAX_NEW_TOKENS'] = os.environ.get('MAX_NEW_TOKENS', '100')
os.environ['GGUF_FILE'] = os.environ.get('GGUF_FILE', "0")  # '1' or '0' # pip install "gguf==0.17.1"
os.environ['GGUF_Q'] = os.environ.get('GGUF_Q', "f16")  # '1' or '0' # pip install "gguf==0.17.1"
os.environ['LLAMA_HOST'] = 'localhost'
os.environ['LLAMA_PORT'] = '8081'
os.environ['SYSTEM_PROMPT'] = os.environ.get('SYSTEM_PROMPT', "You are ChatGPT, an AI assistant. Answer as concisely as possible.")
os.environ['PROMPT'] = os.environ.get('PROMPT', "{question}")
os.environ['TOPIC_ROUTING'] = os.environ.get('TOPIC_ROUTING', '0')
os.environ['LLAMAFILE_FLAGS'] = os.environ.get('LLAMAFILE_FLAGS', "--server --nobrowser --parallel 16 --threads-batch 16 --threads 16 --host localhost --port 8081 --temp 1.0 -to 1800 -cb -c 8096 -b 2048 --verbose")
os.environ['SORT_QUESTIONS'] = os.environ.get('SORT_QUESTIONS', '0')
os.environ['DEFAULT_ANSWER'] = os.environ.get('DEFAULT_ANSWER', "I don't know the answer to that question.")
os.environ['MAX_QUESTION_TOKENS'] = os.environ.get('MAX_QUESTION_TOKENS', '512')
os.environ['COMPLETION_REQUEST_TIMEOUT'] = os.environ.get('COMPLETION_REQUEST_TIMEOUT', '120')  # seconds
os.environ['PROCESS_REQUEST_TIMEOUT'] = os.environ.get('PROCESS_REQUEST_TIMEOUT', '120')  # seconds

class MyModel:
 
	def __init__(self):
		
		env_vars = {k:v for k,v in os.environ.items()}
		print(json.dumps(env_vars, indent=4))
		
		status_code, process = llamafile_setup()
		if not status_code:
			raise RuntimeError("LlamaFile server failed to start.")
		
		self.process = process
		print("LlamaFile server started successfully.")

		# test_code_execution()
		# test_classify_question_topic()

		llamafile_test2()

	def __call__(self, questions):
		question_max_length = int(os.environ.get('MAX_QUESTION_TOKENS', '512'))
		print(f"Received {len(questions)} questions for inference.")
		print(questions)
		original_order = {q['questionID']: idx for idx, q in enumerate(questions)}

		all_questions = []
		# trim long questions to fit in context - 100 (100 tokens for answer)
		for q in questions:
			question = q['question']
			if len(question.split(' ')) > question_max_length:
				question = ' '.join(question.split()[-(question_max_length):])
			all_questions.append({'questionID': q['questionID'], 'question': question})

		# Sort questions by length (longest to shortest) for better batching, keep indexes
		# ALso by lexical order to better caching
		if os.environ.get('SORT_QUESTIONS', '0') == '1':
			all_questions = sorted(all_questions, key=lambda x: (len(x['question'].split()), x['question']))

		if os.environ.get('TOPIC_ROUTING', '0') == '1':
			# classify topics first, then call llamafile_call with topic-specific prompts
			print("Using topic routing for inference.")
			all_questions = classify_question_topic(all_questions, max_workers=int(os.environ['N_WORKERS']))


		results,  elapsed_time, total_output_tokens = llamafile_call(
			system_prompt=os.environ['SYSTEM_PROMPT'],
			questions=all_questions,
			max_workers=int(os.environ['N_WORKERS'])
		)
		if os.environ.get('SORT_QUESTIONS', '0') == '1':
			# restore original order
			results = sorted(results, key=lambda x: original_order[x['questionID']])

		print(results)
		if os.environ.get('DEV', '0') == '1':
			return results, elapsed_time, total_output_tokens

		return results
	
	def __del__(self):
		print("Shutting down LlamaFile server...")
		try:
			self.process.terminate()
			self.process.wait(timeout=10)
			print("LlamaFile server shut down successfully.")
		except subprocess.TimeoutExpired:
			print("LlamaFile server did not shut down in time.")
		except subprocess.CalledProcessError as e:
			print(f"Error shutting down LlamaFile server: {e}")

		try:
			if self.process.poll() is None:  # still running
				self.process.kill()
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