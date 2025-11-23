import gc
import os 
for dirpath, dirnames, filenames in os.walk(os.path.dirname(__file__)):
	for filename in filenames:
		print(os.path.abspath(os.path.join(dirpath, filename)))
		
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["VLLM_USE_V1"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ['FI_PROVIDER'] = 'sockets'

os.environ['NCCL_SOCKET_IFNAME'] = 'eth0' 
os.environ['RAY_ADDRESS'] = '127.0.0.1'
from .config import loadConfig
CONFIG = loadConfig()

class MyModel:
	def __init__(self):
		from .vllm_setup import vllm_setup, initialize_llm, test_vllm
		import multiprocessing

		print("Starting VLLM setup...", flush=True)
		
		def run_setup(config, queue):
			try:
				result = vllm_setup(config)
				queue.put(result)
			except Exception as e:
				queue.put(e)

		queue = multiprocessing.Queue()
		p = multiprocessing.Process(target=run_setup, args=(CONFIG, queue))
		p.start()
		p.join()

		if p.exitcode != 0:
			raise RuntimeError(f"vllm_setup process failed with exit code {p.exitcode}")

		if not queue.empty():
			result = queue.get()
			if isinstance(result, Exception):
				raise result
			model_path, tokenizer_path = result
		else:
			raise RuntimeError("vllm_setup did not return any result")

		gc.collect()
		os.sync()
		print("Initializing LLM...", flush=True)
		self.llm = initialize_llm(model_path, tokenizer_path)
		self.models = [self.llm]
		print("VLLM server started successfully.", flush=True)
		# test_code_execution(CONFIG)
		# test_classify_question_topic(CONFIG)
		test_vllm(CONFIG, self.llm, samples=10)
		print("Tested VLLM call successfully.", flush=True)

	def __call__(self, questions):
		from .vllm_setup import vllm_setup, vllm_call, test_vllm

		print(f"Received {len(questions)} questions for inference.", flush=True)
		print(questions[:10], flush=True)

		# ALso by lexical order to better caching
		results = vllm_call(
			model=self.models[0],  # Assuming single model for simplicity
			questions=questions,
			config=CONFIG
		)

		results = [{"questionID": r['questionID'], "answer": str(r['answer'])} for r in results]
		
		# print(results)
		return results
	

def loadPipeline():
	return MyModel()


if __name__ == '__main__':

	pipeline = loadPipeline()

	questions = [{'questionID': 123, 'question': 'what is the capital of Ireland?'}, 
				 {'questionID': 456, 'question': 'what is the capital of Italy?'}]

	answers = pipeline(questions)

	print(answers)