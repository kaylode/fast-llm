import wandb
import os
import os.path as osp
import json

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


def init_wandb(config):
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
    model_name = config.MODEL_LIST[0]['MODEL_NAME']
    
    exp_name += model_name.replace('/', '-')
    
    tags = [
        f"MODEL:{model_name}", 
        f"JUDGE:{judge_model_name}",
    ]

    # Model configuration from environment variables
    if config.USE_GPU:
        tags.append(f"GPU")
        exp_name += f"-GPU"
    else:
        tags.append(f"CPU")
        exp_name += f"-CPU"
    
    if config.USE_KV_CACHE:
        tags.append(f"KV_CACHE")
        exp_name += f"-KVCache"

    system_prompt = config.Routers.Default.SYSTEM_PROMPT
    user_prompt = config.Routers.Default.PROMPT
    prompt_length = len(system_prompt.split()) + len(user_prompt.split()) if system_prompt and user_prompt else 0
    exp_name += f"-PromptLen{prompt_length}"
    
    max_new_tokens = config.Routers.Default.MAX_NEW_TOKENS
    exp_name += f"-MaxNewTokens{max_new_tokens}"

    if config.MODEL_LIST[0].get('GGUF_FILE', '0') != '0':
        gguf_file = config.MODEL_LIST[0].get('GGUF_FILE', '0')
        gguf_q = gguf_file.split('-')[-1].replace('.gguf', '')
        exp_name += f"-{gguf_q}"
        tags.append(f"GGUF_Q:{gguf_q}")

    if config.MODEL_LIST[0].get('GGUF_Q', '0') != '0':
        gguf_q = config.MODEL_LIST[0].get('GGUF_Q', '0')
        exp_name += f"-Q{gguf_q}"
        tags.append(f"GGUF_Q:{gguf_q}")
    
    if config.TOPIC_ROUTING:
        exp_name += f"-TopicRouting"
        tags.append(f"TOPIC_ROUTING:{config.TOPIC_ROUTING}")

        if config.USE_PYTHON_CODE:
            exp_name += f"-CodeExec"
            tags.append(f"USE_PYTHON_CODE:{config.USE_PYTHON_CODE}")

    if config.SORT_QUESTIONS:
        exp_name += f"-SortQuestions"
        tags.append(f"SORT_QUESTIONS:{config.SORT_QUESTIONS}")

    ## Get result folder to save evaluation resutls
    result_folder_base = get_env_var('RESULT_FOLDER', 'pre-finale', 'results')
    result_folder = os.path.join(result_folder_base, exp_name)
    i = 1
    while os.path.exists(result_folder):
        _exp_name = f"{exp_name}_{i}"
        result_folder = os.path.join(result_folder_base, _exp_name)
        i += 1
    exp_name = _exp_name if i > 1 else exp_name
    os.makedirs(result_folder, exist_ok=True)

    if do_log_wandb:
        wandb_kwargs = {
            "name": exp_name,
            "entity": wandb_entity,
            "project": wandb_project,
            "reinit": True,
            "group": f"pre-finale",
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
    
    return result_folder, do_log_wandb


def save_results(results_out_path, do_log_wandb, results, answers, elapsed_time, total_output_tokens, questions_answers_pairs, result_folder, topic_scores):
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


    results['num_samples'] = len(answers)
    results['execution_time'] = elapsed_time
    results['execution_time_per_sample'] = results['execution_time'] / len(answers)
    results['num_generated_tokens'] = total_output_tokens
    results['avg_num_generated_tokens'] = total_output_tokens / (len(answers) + 1e-8)
    results['throughput'] = total_output_tokens / elapsed_time

    json.dump(results, open(f'{results_out_path}', 'w'), indent=4)
    print("Evaluation Results:")
    print(json.dumps(results, indent=4))



def calculate_total_output_tokens(answers):
    breakpoint()
    total_output_tokens = 0
    for ans in answers:
        if 'output_tokens' in ans:
            total_output_tokens += ans['output_tokens']
    return total_output_tokens