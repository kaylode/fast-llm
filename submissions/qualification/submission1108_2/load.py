import os
import time
import subprocess
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

## Adjust these when submitting to leaderboard
## During local testing, these can be overriden by setting in the .env file
from .llamafile_setup import llamafile_setup, llamafile_test, llamafile_test2, llamafile_call

os.environ['SRC_CACHE_DIR'] = r'/app/src'
os.environ['MODEL_CACHE_DIR'] = r'/app/models'
os.environ['DEV'] = '0'
os.environ['MODEL_NAME'] = 'google/gemma-3-1b-it'

os.environ['BATCH_SIZE'] = '2048'
os.environ['CTX_SIZE'] = '8096'
os.environ['N_PROCESS'] = '16'
os.environ['MAX_NEW_TOKENS'] = '10'
os.environ['GGUF_FILE'] = '/app/src/inferencePipeline/gemma-3-1b-it-qat-Q4_0.gguf'  # '1' or '0' # pip install "gguf==0.17.1"
os.environ['GGUF_Q'] = "0"  # '1' or '0' # pip install "gguf==0.17.1"
os.environ['LLAMA_HOST'] = '127.0.0.1'
os.environ['LLAMA_PORT'] = '8080'

class MyModel:
	# PROMPT = 'provide a brief answer to the following question: {question}'
	SYSTEM_PROMPT="""You are a concise and accurate question-answering assistant.
Your task is to answer the question directly and briefly, without providing any explanation or extra text.

Instructions:

- The question will be about math, geography, or history.
- Always give a short, factual, and correct answer — no reasoning or justification.
- If the question is multiple choice, respond only with the correct option letter or text.
- If the question is math-related, you may reason briefly but then output the final numeric or symbolic answer.
- Do not include phrases like “The answer is…”, just the answer itself.
- Keep the response as short as possible
- Keep the answer to ten words or less"""
	# SYSTEM_PROMPT = "You are a helpful assistant that provides concise answers to questions."
	PROMPT = 'Please provide a brief answer to the following question: {question}'
 
	def __init__(self):
		status_code, process = llamafile_setup()
		if not status_code:
			raise RuntimeError("LlamaFile server failed to start.")
		
		self.process = process
		print("LlamaFile server started successfully.")
		# llamafile_test2()

	def __call__(self, questions):
		question_max_length = (int(os.environ['CTX_SIZE']) // int(os.environ['N_PROCESS'])) - int(os.environ['MAX_NEW_TOKENS'] )
		print(f"Received {len(questions)} questions for inference.")
		all_questions = []
		# trim long questions to fit in context - 100 (100 tokens for answer)
		for q in questions:
			question = q['question']
			if len(question.split(' ')) > question_max_length:
				question = ' '.join(question.split()[-(question_max_length):])
			all_questions.append({'questionID': q['questionID'], 'question': question})

		results = llamafile_call(
			system_prompt=self.SYSTEM_PROMPT,
			questions=all_questions,
			max_workers=4
		)

		print(results)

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