import os
import os.path as osp
import time
import json
import wandb

from dotenv import load_dotenv
load_dotenv()

from inferencePipeline import loadPipeline
from fastllm_evaluation.metrics import MetricEvaluation
from fastllm_evaluation.dataloader import load_benchmark_questions, load_latency_benchmark_questions
from fastllm_evaluation.utilities import seed_everything

def get_env_var(key, default=None, cast_type=None):
    """Get environment variable with optional type casting"""
    value = os.environ.get(key, default)
    if value is None or value == 'None':
        return None
    if cast_type == bool:
        return value.lower() in ('1', 'true', 'yes', 'on')
    elif cast_type == int:
        return int(value)
    elif cast_type == float:
        return float(value)
    return value

def run_evaluation():
    version = get_env_var('VERSION', '1611')
    NUM_SAMPLES = get_env_var('NUM_SAMPLES', None, int)
    mode = get_env_var('MODE', f'benchmark-{version}-pre-finale')

    if mode.startswith('latency'):
        data_func = load_latency_benchmark_questions
    else:
        data_func = load_benchmark_questions

    # Load the inference pipeline 
    seed_everything(get_env_var('SEED', '42', int))

    # Wandb configuration
    wandb_mode = get_env_var('WANDB_MODE', 'offline')
    do_log_wandb = wandb_mode != 'offline'
    
    if not do_log_wandb:
        os.environ['WANDB_MODE'] = 'offline'
    
    wandb_project = get_env_var('WANDB_PROJECT', 'fast-llm-benchmark')
    wandb_entity = get_env_var('WANDB_ENTITY', None)
    
    # Judge model configuration
    judge_model_name = get_env_var('JUDGE_MODEL_NAME', 'localhost')

    exp_name = ""
    model_name = get_env_var('MODEL_NAME', 'google/gemma-3-4b-it')
    exp_name += model_name.replace('/', '-')
    
    tags = [
        f"MODEL:{model_name}", 
        f"JUDGE:{judge_model_name}",
    ]

    # Model configuration from environment variables
    if get_env_var('USE_GPU', '0') != '0':
        tags.append(f"GPU")
        exp_name += f"-GPU"
    else:
        tags.append(f"CPU")
        exp_name += f"-CPU"
    
    if get_env_var('USE_KV_CACHE', '0') != '0':
        kv_cache_value = get_env_var('USE_KV_CACHE')
        tags.append(f"KV_CACHE:{kv_cache_value}")
        exp_name += f"-KVCache{kv_cache_value}"
    
    if get_env_var('USE_RAG', '0') != '0':
        rag_value = get_env_var('USE_RAG')
        tags.append(f"RAG:{rag_value}")
        exp_name += f"-RAG"

    system_prompt = get_env_var('SYSTEM_PROMPT', None)
    user_prompt = get_env_var('PROMPT', None)
    prompt_length = len(system_prompt.split()) + len(user_prompt.split()) if system_prompt and user_prompt else 0
    exp_name += f"-PromptLen{prompt_length}"
    
    max_new_tokens = get_env_var('MAX_NEW_TOKENS', '100')
    os.environ['MAX_NEW_TOKENS'] = max_new_tokens
    exp_name += f"-MaxNewTokens{max_new_tokens}"

    if get_env_var('SPECULATIVE_DECODING', '0') != '0':
        spec_decoding_value = get_env_var('SPECULATIVE_DECODING')
        tags.append(f"SPEC_DECODING:{spec_decoding_value}")
        exp_name += f"-Speculative"
        
        assistant_model = get_env_var('ASSISTANT_MODEL_NAME', '0')
        if assistant_model != '0':
            tags.append(f"ASSISTANT_MODEL:{assistant_model}")
            exp_name += f"-Assistant-{assistant_model.replace('/', '-')}"
    
    if get_env_var('ATTENTION_TYPE', '0') != '0':
        attention_type = get_env_var('ATTENTION_TYPE')
        exp_name += f"-Attn{attention_type}"
        tags.append(f"ATTENTION_TYPE:{attention_type}")
    
    if get_env_var('USE_FLASH_ATTENTION', '0') != '0':
        exp_name += f"-FlashAttn"
        tags.append(f"USE_FLASH_ATTENTION:{get_env_var('USE_FLASH_ATTENTION')}")
    
    if get_env_var('WARM_UP_INIT', '0') != '0':
        exp_name += f"-WarmUp"
        tags.append(f"WARM_UP_INIT:{get_env_var('WARM_UP_INIT')}")
    
    if get_env_var('TORCH_COMPILE', '0') != '0':
        exp_name += f"-TorchCompile"
        tags.append(f"TORCH_COMPILE:{get_env_var('TORCH_COMPILE')}")
    
    if get_env_var('GGUF', '0') != '0':
        exp_name += f"-GGUF"
        tags.append(f"GGUF:{get_env_var('GGUF')}")
    
    if get_env_var('MEMORY_EFFICIENT', '0') != '0':
        exp_name += f"-MemEfficient"
        tags.append(f"MEMORY_EFFICIENT:{get_env_var('MEMORY_EFFICIENT')}")
    
    if get_env_var('FUSE_LAYERS', '0') != '0':
        exp_name += f"-FuseLayers"
        tags.append(f"FUSE_LAYERS:{get_env_var('FUSE_LAYERS')}")
    
    batch_size = get_env_var('BATCH_SIZE', '1')
    if batch_size not in ['0', '1']:
        exp_name += f"-BatchSize{batch_size}"
        tags.append(f"BATCH_SIZE:{batch_size}")
    
    if get_env_var('GGUF_FILE', '0') != '0':
        gguf_file = get_env_var('GGUF_FILE')
        gguf_q = gguf_file.split('-')[-1].replace('.gguf', '')
        exp_name += f"-{gguf_q}"
        tags.append(f"GGUF_Q:{gguf_q}")

    if get_env_var('GGUF_Q', '0') != '0':
        gguf_q = get_env_var('GGUF_Q')
        exp_name += f"-Q{gguf_q}"
        tags.append(f"GGUF_Q:{gguf_q}")
    
    if get_env_var('N_PROCESS', '0') != '0':
        n_proc = get_env_var('N_PROCESS')
        exp_name += f"-NProcess{n_proc}"
        tags.append(f"N_PROCESS:{n_proc}")
    
    if get_env_var('CTX_SIZE', '0') != '0':
        ctx_size = get_env_var('CTX_SIZE')
        exp_name += f"-Ctx{ctx_size}"
        tags.append(f"CTX_SIZE:{ctx_size}")

    if get_env_var('TOPIC_ROUTING', '0') != '0':
        exp_name += f"-TopicRouting"
        tags.append(f"TOPIC_ROUTING:{get_env_var('TOPIC_ROUTING')}")

        if get_env_var('USE_PYTHON_CODE', '0') != '0':
            exp_name += f"-CodeExec"
            tags.append(f"USE_PYTHON_CODE:{get_env_var('USE_PYTHON_CODE')}")

    if get_env_var('SORT_QUESTIONS', '0') != '0':
        exp_name += f"-SortQuestions"
        tags.append(f"SORT_QUESTIONS:{get_env_var('SORT_QUESTIONS')}")

    print("Loading pipeline")
    pipeline = loadPipeline()

    questions = data_func(version=version, num_samples=NUM_SAMPLES)

    result_folder_base = get_env_var('RESULT_FOLDER', './results')
    result_folder = os.path.join(result_folder_base, mode, exp_name)
    i = 1
    while os.path.exists(result_folder):
        _exp_name = f"{exp_name}_{i}"
        result_folder = os.path.join(result_folder_base, mode, _exp_name)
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
        
        # Log configuration as environment variables
        config_dict = {
            'model_name': model_name,
            'judge_model_name': judge_model_name,
            'num_samples': len(questions),
            'version': version,
            'mode': mode,
        }
        wandb.config.update(config_dict)

    # Save environment variables as config
    config_to_save = {}
    for key, value in os.environ.items():
        config_to_save[key] = value

    if do_log_wandb:
        wandb.run.config.update(config_to_save)
    
    with open(f'{result_folder}/config.json', 'w') as f:
        json.dump(config_to_save, f, indent=4)

    print(f"Number of questions loaded: {len(questions)}")
    print("Start inferencing")
    question_orders = {q['questionID']: idx for idx, q in enumerate(questions)}
    assert len(question_orders) == len(questions), "Duplicate questionIDs found."
    # Start 
    start_time = time.perf_counter()
    if os.environ.get('DEV', '0') == '1':
        answers, elapsed_time, total_output_tokens = pipeline(questions)
    else:
        answers = pipeline(questions)
    elapsed_time2 = time.perf_counter()- start_time
    print(f'Total inference time: {elapsed_time2:.2f} seconds')

    # Order the answers according to questions
    answers = sorted(answers, key=lambda x: question_orders[x['questionID']])

    if not mode.startswith('latency'):
        questions_answers_pairs = []
        topic_scores = []
        for q, a in zip(questions, answers):
            qa_dict = {
                'topic': q.get('topic', 'unknown'),
                'question_type': q.get('question_type', 'unknown'),
                'dataset_name': q.get('dataset_name', 'unknown'),
                'questionID': q['questionID'],
                'question': q['question'],
                'ground_truth': q.get('ground_truth', q.get('answer', '')),
                'answer': a['answer'],
                'predicted_topic': a.get('topic', None)
            }
            if 'python_code' in a:
                qa_dict['python_code'] = a['python_code']
            if 'code_exec_error' in a:
                qa_dict['code_exec_error'] = a['code_exec_error']
            questions_answers_pairs.append(qa_dict)
            q_topic = q.get('topic', 'unknown')
            a_topic = a.get('topic', None)

            if os.environ.get('TOPIC_ROUTING', '0') == '1':
                if q_topic == a_topic or (q_topic not in ['history', 'geography', 'algebra']) or (q_topic == 'algebra' and a_topic == 'math'):
                    topic_scores.append(1)
                else:
                    topic_scores.append(0)

        json.dump(questions_answers_pairs, open(f'{result_folder}/answers.json', 'w'), indent=4)

        if topic_scores:
            topic_accuracy = sum(topic_scores) / len(topic_scores)
            print(f"Topic Classification Accuracy: {topic_accuracy*100:.2f}%")
            if do_log_wandb:
                wandb.run.log({'topic_classification_accuracy': topic_accuracy})

        results = {
            'detail': questions_answers_pairs
        }

        # Judge model kwargs from environment variables
        judge_kwargs = {}
        if get_env_var('JUDGE_TEMPERATURE'):
            judge_kwargs['temperature'] = get_env_var('JUDGE_TEMPERATURE', cast_type=float)
        if get_env_var('JUDGE_MAX_TOKENS'):
            judge_kwargs['max_new_tokens'] = get_env_var('JUDGE_MAX_TOKENS', cast_type=int)
        if get_env_var('JUDGE_BATCH_SIZE'):
            judge_kwargs['batch_size'] = get_env_var('JUDGE_BATCH_SIZE', cast_type=int)
        
        evaluator = MetricEvaluation(
            judge_model_name=judge_model_name,
            judge_model_kwargs=judge_kwargs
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

        # Score per topic
        score_per_topics ={}
        for score_dict, item in zip(results['detail'], questions_answers_pairs):
            topic = item.get('topic', 'unknown')
            if topic not in score_per_topics:
                score_per_topics[topic] = {
                    'total': 0,
                    'count': 0
                }
            score_per_topics[topic]['total'] += score_dict.get('score', 0)
            score_per_topics[topic]['count'] += 1
        for topic in score_per_topics:
            total = score_per_topics[topic]['total']
            count = score_per_topics[topic]['count']
            score_per_topics[topic] = total / count if count > 0 else 0.0
        results['score_per_topics'] = score_per_topics

        if do_log_wandb:
            wandb.run.log(score_per_topics)

        # Score per question type
        score_per_question_types ={}
        for score_dict, item in zip(results['detail'], questions_answers_pairs):
            question_type = item.get('question_type', 'unknown')
            if question_type not in score_per_question_types:
                score_per_question_types[question_type] = {
                    'total': 0,
                    'count': 0
                }
            score_per_question_types[question_type]['total'] += score_dict.get('score', 0)
            score_per_question_types[question_type]['count'] += 1
        for question_type in score_per_question_types:
            total = score_per_question_types[question_type]['total']
            count = score_per_question_types[question_type]['count']
            score_per_question_types[question_type] = total / count if count > 0 else 0.0
        results['score_per_question_types'] = score_per_question_types
        if do_log_wandb:
            wandb.run.log(score_per_question_types)

        if topic_scores:
            topic_accuracy = sum(topic_scores) / len(topic_scores)
            results['topic_classification_accuracy'] = topic_accuracy

    else:
        results = {}

    results['num_samples'] = len(answers)
    results['execution_time'] = elapsed_time
    results['execution_time_per_sample'] = results['execution_time'] / len(answers)
    results['num_generated_tokens'] = total_output_tokens
    results['avg_num_generated_tokens'] = total_output_tokens / (len(answers) + 1e-8)
    results['throughput'] = total_output_tokens / elapsed_time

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