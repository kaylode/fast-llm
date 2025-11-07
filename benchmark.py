import os
import os.path as osp
import time
import json
import hydra
import wandb
from omegaconf import OmegaConf, DictConfig

from dotenv import load_dotenv
load_dotenv()

from inferencePipeline import loadPipeline
from fastllm_evaluation.metrics import MetricEvaluation
from fastllm_evaluation.dataloader import load_benchmark_questions, load_latency_benchmark_questions
from fastllm_evaluation.utilities import seed_everything

version = '0511'
NUM_SAMPLES = None
# mode = 'latency-benchmark'
mode = f'benchmark-{version}-gguf'
# mode = f'benchmark-{version}-gguf'
# mode = 'submission'

if mode.startswith('latency'):
    load_benchmark_questions = load_latency_benchmark_questions

@hydra.main(version_base=None, config_path="fastllm_evaluation/configs/models", config_name="gemma3_4b")
def run_evaluation(args: DictConfig):
    # Load the inference pipeline 
    seed_everything(42)

    do_log_wandb = args.wandb.mode != 'offline'
    if not do_log_wandb:
        os.environ['WANDB_MODE'] = 'offline'
    else:
        wandb_project = args.wandb.project
        wandb_entity = args.wandb.entity

    exp_name = ""

    model_name = args.model.name
    os.environ['MODEL_NAME'] = model_name
    exp_name += model_name.replace('/', '-')
    tags = [
        f"MODEL:{model_name}", 
        f"JUDGE:{args.judge_model.name}",
    ]

    if 'use_gpu' in args.model and str(args.model.use_gpu) != '0':
        os.environ['USE_GPU'] = str(args.model.use_gpu)
        tags.append(f"GPU")
        exp_name += f"-GPU"
    else:
        tags.append(f"CPU")
        exp_name += f"-CPU"
    if 'use_kv_cache' in args.model and str(args.model.use_kv_cache) != '0':
        os.environ['USE_KV_CACHE'] = str(args.model.use_kv_cache)
        tags.append(f"KV_CACHE:{str(args.model.use_kv_cache)}")
        exp_name += f"-KVCache{str(args.model.use_kv_cache)}"
    if 'use_rag' in args.model and str(args.model.use_rag) != '0':
        os.environ['USE_RAG'] = str(args.model.use_rag)
        tags.append(f"RAG:{str(args.model.use_rag)}")
        exp_name += f"-RAG"
    os.environ['MAX_NEW_TOKENS'] = str(args.model.get('max_new_tokens', 100))
    exp_name += f"-MaxNewTokens{os.environ['MAX_NEW_TOKENS']}"

    if 'speculative_decoding' in args.model and str(args.model.speculative_decoding) != '0':
        os.environ['SPECULATIVE_DECODING'] = str(args.model.speculative_decoding)
        tags.append(f"SPEC_DECODING:{str(args.model.speculative_decoding)}")
        exp_name += f"-Speculative"
        if 'assistant_model_name' in args.model and str(args.model.assistant_model_name) != '0':
            os.environ['ASSISTANT_MODEL_NAME'] = str(args.model.assistant_model_name)
            tags.append(f"ASSISTANT_MODEL:{str(args.model.assistant_model_name)}")
            exp_name += f"-Assistant-{args.model.assistant_model_name.replace('/', '-')}"

    if 'quantization' in args.model and str(args.model.quantization) != '0':
        os.environ['QUANTIZATION'] = str(args.model.quantization)
        exp_name += f"-Quantized{args.model.quantization}"
        tags.append(f"QUANTIZATION:{str(args.model.quantization)}")
    if 'attention_type' in args.model and str(args.model.attention_type) != '0':
        os.environ['ATTENTION_TYPE'] = str(args.model.attention_type)
        exp_name += f"-Attn{args.model.attention_type}"
        tags.append(f"ATTENTION_TYPE:{str(args.model.attention_type)}")
    if 'warm_up_init' in args.model and str(args.model.warm_up_init) != '0':
        os.environ['WARM_UP_INIT'] = str(args.model.warm_up_init)
        exp_name += f"-WarmUp"
        tags.append(f"WARM_UP_INIT:{str(args.model.warm_up_init)}")
    if 'torch_compile' in args.model and str(args.model.torch_compile) != '0':
        os.environ['TORCH_COMPILE'] = str(args.model.torch_compile)
        exp_name += f"-TorchCompile"
        tags.append(f"TORCH_COMPILE:{str(args.model.torch_compile)}")
    if 'gguf' in args.model and str(args.model.gguf) != '0':
        os.environ['GGUF'] = str(args.model.gguf)
        exp_name += f"-GGUF"
        tags.append(f"GGUF:{str(args.model.gguf)}")
    if 'memory_efficient' in args.model and str(args.model.memory_efficient) != '0':
        os.environ['MEMORY_EFFICIENT'] = str(args.model.memory_efficient)
        exp_name += f"-MemEfficient"
        tags.append(f"MEMORY_EFFICIENT:{str(args.model.memory_efficient)}")
    if 'fuse_layers' in args.model and str(args.model.fuse_layers) != '0':
        os.environ['FUSE_LAYERS'] = str(args.model.fuse_layers)
        exp_name += f"-FuseLayers"
        tags.append(f"FUSE_LAYERS:{str(args.model.fuse_layers)}")
    if 'batch_size' in args.model and str(args.model.batch_size) not in ['0', '1']:
        os.environ['BATCH_SIZE'] = str(args.model.batch_size)
        exp_name += f"-BatchSize{args.model.batch_size}"
        tags.append(f"BATCH_SIZE:{str(args.model.batch_size)}")
    if 'gguf_file' in args.model and str(args.model.gguf_file) != '0':
        os.environ['GGUF_FILE'] = str(args.model.gguf_file)
    if 'gguf_q' in args.model and str(args.model.gguf_q) != '0':
        os.environ['GGUF_Q'] = str(args.model.gguf_q)
        exp_name += f"-Q{args.model.gguf_q}"
        tags.append(f"GGUF_Q:{str(args.model.gguf_q)}")
    if 'n_proc' in args.model and str(args.model.n_proc) != '0':
        os.environ['N_PROCESS'] = str(args.model.n_proc)
        exp_name += f"-NProcess{args.model.n_proc}"
        tags.append(f"N_PROCESS:{str(args.model.n_proc)}")

    print("Loading pipeline")
    pipeline = loadPipeline()

    if mode.startswith('latency'):
        # Long-answer questions for latency benchmark
        questions = [
            {'questionID': 1, 'question': 'Explain the theory of relativity in simple terms.'},
            {'questionID': 2, 'question': 'What are the main differences between Python and Java?'},
            {'questionID': 3, 'question': 'How does photosynthesis work in plants?'},
            {'questionID': 4, 'question': 'What is the significance of the Mona Lisa painting?'},
        ]
        questions *= 8  # Duplicate to increase number of samples
    else:
        questions = load_benchmark_questions(version=version, num_samples=NUM_SAMPLES)

    result_folder = os.path.join(args.globals.result_folder, mode, exp_name)
    i = 1
    while os.path.exists(result_folder):
        _exp_name = f"{exp_name}_{i}"
        result_folder = os.path.join(args.globals.result_folder, mode, _exp_name)
        i += 1
    exp_name = _exp_name if i > 1 else exp_name

    os.makedirs(result_folder, exist_ok=True)
    
    if do_log_wandb:
        wandb_kwargs = {
            "name": exp_name,
            "entity": wandb_entity,
            "project": wandb_project,
            "reinit": True,
            "group": f"{mode}",
            "job_type": "test",
            "tags": tags,
            "resume": "allow",
            "dir": osp.join(result_folder),
        }
        wandb.init(**wandb_kwargs)
        wandb.run.config.update(OmegaConf.to_container(args, resolve=True))
        wandb.run.config.update({
            'num_samples': len(questions),
        })

    print(f"Number of questions loaded: {len(questions)}")
    print("Start inferencing")
    # Start 
    start_time = time.perf_counter() 
    answers = pipeline(questions)
    elapsed_time = time.perf_counter()- start_time
    print(f'Total inference time: {elapsed_time:.2f} seconds')

    if not mode.startswith('latency'):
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

        print(questions_answers_pairs)
        
        evaluator = MetricEvaluation(
            judge_model_name=args.judge_model.name,
            judge_model_kwargs=args.judge_model.get('kwargs', {})
        )
        results = evaluator(questions_answers_pairs)

        score_per_datasets ={}
        for score_dict, item in zip(results['detail'], questions_answers_pairs):
            dataset_name = item.get('dataset_name', 'unknown')
            if dataset_name not in score_per_datasets:
                score_per_datasets[dataset_name] = {
                    'total': 0,
                    'count': 0
                }
            score_per_datasets[dataset_name]['total'] += score_dict.get('score', 0)
            score_per_datasets[dataset_name]['count'] += 1
        for dataset_name in score_per_datasets:
            total = score_per_datasets[dataset_name]['total']
            count = score_per_datasets[dataset_name]['count']
            score_per_datasets[dataset_name] = total / count if count > 0 else 0.0
        results['score_per_datasets'] = score_per_datasets
    else:
        results = {}

    results['num_samples'] = len(answers)
    results['execution_time'] = elapsed_time
    results['execution_time_per_sample'] = elapsed_time / len(answers)
    results['avg_tokens_per_second'] = sum([item['tokens_per_second'] for item in answers if item['tokens_per_second'] is not None]) / (len([item for item in answers if item['tokens_per_second'] is not None]) + 1e-8)
    results['num_generated_tokens'] = sum([item['num_generated_tokens'] for item in answers if item['num_generated_tokens'] is not None])
    results['avg_num_generated_tokens'] = sum([item['num_generated_tokens'] for item in answers if item['num_generated_tokens'] is not None]) / (len([item for item in answers if item['num_generated_tokens'] is not None]) + 1e-8)
    results['throughput'] = results['num_generated_tokens'] / elapsed_time if elapsed_time > 0 else 0.0

    json.dump(results, open(f'{result_folder}/metrics_output.json', 'w'), indent=4)
    print("Evaluation Results:")
    print(json.dumps(results, indent=4))

    
    # Log the metrics to wandb
    score = {k:v for k,v in results.items() if isinstance(v, (int, float))}
    if do_log_wandb:
        wandb.run.log(score)
        wandb.finish()


if __name__ == '__main__':
    run_evaluation()