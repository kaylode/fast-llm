import os
import os.path as osp
import time
import json
import pandas as pd
import rich
from dotenv import load_dotenv
load_dotenv()

from inferencePipeline import loadPipeline
# from fastllm_evaluation.metrics import MetricEvaluation
from fastllm_evaluation.utilities import seed_everything

NUM_SAMPLES = 100


def run_evaluation():
    seed_everything(42)

    # performance settings
    # $(nproc)/2
    N_PROCESS = os.cpu_count() 
    NUM_INSTANCES = 1
    NUM_SLOT_PER_INSTANCE = min(N_PROCESS // NUM_INSTANCES, 4)
    os.environ['NUM_INSTANCES'] = str(NUM_INSTANCES)
    os.environ['NUM_SLOT_PER_INSTANCE'] = str(NUM_SLOT_PER_INSTANCE)
    LLAMAFILE_FLAGS = f"""--server --nobrowser \
    --parallel {NUM_SLOT_PER_INSTANCE} --threads-batch {N_PROCESS // NUM_INSTANCES} --threads {N_PROCESS // NUM_INSTANCES} \
    --host localhost \
    --port 8080 \
    -to 60 \
    -cb \
    --mlock \
    --no-mmap \
    --flash-attn \
    --verbose \
    """
    LLAMAFILE_FLAGS += """ \
    --temp 0 \
    """
    # --top-k 20 \
    # --top-p 0.8 \
    # -c 8192 
    # --precise \
    # accuracy settings
    os.environ['LLAMAFILE_FLAGS'] = LLAMAFILE_FLAGS

    # model_name = args.model.name
    # os.environ['MODEL_NAME'] = model_name
    # exp_name += model_name.replace('/', '-')
    # tags = [
    #     f"MODEL:{model_name}", 
    #     f"JUDGE:{args.judge_model.name}",
    # ]
    
    # if 'gguf' in args.model and str(args.model.gguf) != '0':
    #     os.environ['GGUF'] = str(args.model.gguf)
    #     exp_name += f"-GGUF"
    # if 'gguf_file' in args.model and str(args.model.gguf_file) != '0':
    #     os.environ['GGUF_FILE'] = str(args.model.gguf_file)
    # if 'gguf_q' in args.model and str(args.model.gguf_q) != '0':
    #     os.environ['GGUF_Q'] = str(args.model.gguf_q)
    #     exp_name += f"-Q{args.model.gguf_q}"
    # if 'n_proc' in args.model and str(args.model.n_proc) != '0':
    #     os.environ['N_PROCESS'] = str(args.model.n_proc)
    #     exp_name += f"-NProcess{args.model.n_proc}"
    # if 'ctx_size' in args.model and str(args.model.ctx_size) != '0':
    #     os.environ['CTX_SIZE'] = str(args.model.ctx_size)
    #     exp_name += f"-Ctx{args.model.ctx_size}"
    
    outputdir = '/app/src/inferencePipeline/'
    print("Loading pipeline")
    pipeline = loadPipeline()
    df = pd.read_csv(f'/app/src/inferencePipeline/questions_1611.csv')
    questions = df.to_dict(orient='records')

    print(f"Number of questions loaded: {len(questions)}")
    print("Start inferencing")
    # Start 
    start_time = time.perf_counter() 
    answers = pipeline(questions)
    elapsed_time = time.perf_counter()- start_time
    print(f'Total inference time: {elapsed_time:.2f} seconds')

    questions_answers_pairs = []
    for q, a in zip(questions, answers):
        questions_answers_pairs.append({
            'dataset_name': q.get('dataset_name', 'unknown'),
            'questionID': q['questionID'],
            'question': q['question'],
            'ground_truth': q.get('ground_truth', q.get('answer', '')),
            'answer': a['answer'],
            'tokens_per_second': a['tokens_per_second']
        })

    results = {
        'detail': questions_answers_pairs
    }

    json.dump(questions_answers_pairs, open(f'{outputdir}/qa_pairs.json', 'w'), indent=4)
    print("Saved Q&A pairs to", f'{outputdir}/qa_pairs.json')
    # # ------
    # evaluator = MetricEvaluation(
    #     judge_model_name=args.judge_model.name,
    #     judge_model_kwargs=args.judge_model.get('kwargs', {})
    # )
    # results = evaluator(questions_answers_pairs)

    # score_per_datasets ={}
    # for score_dict, item in zip(results['detail'], questions_answers_pairs):
    #     dataset_name = item.get('dataset_name', 'unknown')
    #     if dataset_name not in score_per_datasets:
    #         score_per_datasets[dataset_name] = {
    #             'total': 0,
    #             'count': 0
    #         }
    #     score_per_datasets[dataset_name]['total'] += score_dict.get('score', 0)
    #     score_per_datasets[dataset_name]['count'] += 1
    # for dataset_name in score_per_datasets:
    #     total = score_per_datasets[dataset_name]['total']
    #     count = score_per_datasets[dataset_name]['count']
    #     score_per_datasets[dataset_name] = total / count if count > 0 else 0.0
    # results['score_per_datasets'] = score_per_datasets
    # ------
    results['num_samples'] = len(answers)
    results['execution_time'] = elapsed_time
    results['execution_time_per_sample'] = elapsed_time / len(answers)
    results['num_generated_tokens'] = sum([item['num_generated_tokens'] for item in answers if item['num_generated_tokens'] is not None])
    results['avg_num_generated_tokens'] = sum([item['num_generated_tokens'] for item in answers if item['num_generated_tokens'] is not None]) / (len([item for item in answers if item['num_generated_tokens'] is not None]) + 1e-8)
    results['throughput'] = results['num_generated_tokens'] / elapsed_time if elapsed_time > 0 else 0.0
    json.dump(results, open(f'{outputdir}/metrics_output.json', 'w'), indent=4)
    
    # Log the metrics to wandb
    score = {k:v for k,v in results.items() if isinstance(v, (int, float))}
    rich.print("Logging metrics:", score)

if __name__ == '__main__':
    run_evaluation()