import os
import time
import json
import subprocess
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

## Adjust these when submitting to leaderboard
## During local testing, these can be overriden by setting in the .env file
from .llamafile_setup import llamafile_setup, llamafile_test, llamafile_test2, llamafile_call

os.environ['SRC_CACHE_DIR'] = os.environ.get('SRC_CACHE_DIR', r'/app/src')
os.environ['MODEL_CACHE_DIR'] = os.environ.get('MODEL_CACHE_DIR', r'/app/models')
os.environ['DEV'] = os.environ.get('DEV', '0')
os.environ['MODEL_NAME'] = os.environ.get('MODEL_NAME', 'google/gemma-3-4b-it')

os.environ['BATCH_SIZE'] = os.environ.get('BATCH_SIZE', '2048')
os.environ['CTX_SIZE'] = os.environ.get('CTX_SIZE', '2048')
os.environ['N_PROCESS'] = os.environ.get('N_PROCESS', '4')
os.environ['N_WORKERS'] = os.environ.get('N_WORKERS', '16')
os.environ['MAX_NEW_TOKENS'] = os.environ.get('MAX_NEW_TOKENS', '100')
os.environ['GGUF_FILE'] = os.environ.get('GGUF_FILE', "0")  # '1' or '0' # pip install "gguf==0.17.1"
os.environ['GGUF_Q'] = os.environ.get('GGUF_Q', "f16")  # '1' or '0' # pip install "gguf==0.17.1"
os.environ['LLAMA_HOST'] = os.environ.get('LLAMA_HOST', '127.0.0.1')
os.environ['LLAMA_PORT'] = os.environ.get('LLAMA_PORT', '8080')
os.environ['SYSTEM_PROMPT'] = os.environ.get('SYSTEM_PROMPT', "You are ChatGPT, an AI assistant. Answer as concisely as possible.")
os.environ['PROMPT'] = os.environ.get('PROMPT', "{question}")

class MyModel:

	SYSTEM_PROMPT = os.environ['SYSTEM_PROMPT']
	PROMPT = os.environ['PROMPT']
 
	def __init__(self):
		
		env_vars = {k:v for k,v in os.environ.items()}
		print(json.dumps(env_vars, indent=4))
		
		status_code, process = llamafile_setup()
		if not status_code:
			raise RuntimeError("LlamaFile server failed to start.")
		
		self.process = process
		print("LlamaFile server started successfully.")

		llamafile_test2()

	def __call__(self, questions):
		question_max_length = (int(os.environ['CTX_SIZE']) // int(os.environ['N_PROCESS'])) - int(os.environ['MAX_NEW_TOKENS'] )
		print(f"Received {len(questions)} questions for inference.")
		print(questions)
		all_questions = []
		# trim long questions to fit in context - 100 (100 tokens for answer)
		for q in questions:
			question = q['question']
			if len(question.split(' ')) > question_max_length:
				question = ' '.join(question.split()[-(question_max_length):])
			all_questions.append({'questionID': q['questionID'], 'question': question})

		results,  elapsed_time, total_output_tokens = llamafile_call(
			system_prompt=self.SYSTEM_PROMPT,
			questions=all_questions,
			max_workers=int(os.environ['N_WORKERS'])
		)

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