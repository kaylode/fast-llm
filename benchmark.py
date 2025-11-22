import time
import wandb

from dotenv import load_dotenv
load_dotenv()

from inferencePipeline import loadPipeline, loadConfig
from fastllm_evaluation.metrics import MetricEvaluation
from fastllm_evaluation.dataloader import load_questions_from_file
from fastllm_evaluation.utilities import seed_everything, init_wandb, get_env_var

def run_evaluation():
    
    # Load the inference pipeline 
    seed_everything(get_env_var('SEED', '42', int))

    # Load configuration
    config = loadConfig()
    result_folder, do_log_wandb = init_wandb(config)
    questions = load_questions_from_file(config.datasets)
    print(f"Number of questions loaded: {len(questions)}")


    # Load pipeline
    print("Loading pipeline")
    pipeline = loadPipeline()

    print("Start inferencing")
    start_time = time.perf_counter()
    answers = pipeline(questions)
    elapsed_time = time.perf_counter()- start_time
    print(f'Total inference time: {elapsed_time:.2f} seconds')

    # Judge model kwargs from environment variables
    evaluator = MetricEvaluation(
        judge_model_name=get_env_var('JUDGE_MODEL_NAME', 'localhost'),
        topic_classification=config.TOPIC_ROUTING,
        result_folder=result_folder,
        do_log_wandb=do_log_wandb,
        judge_model_kwargs={
            'temperature': get_env_var('JUDGE_TEMPERATURE', cast_type=float),
            'max_new_tokens': get_env_var('JUDGE_MAX_TOKENS', cast_type=int),
            'batch_size': get_env_var('JUDGE_BATCH_SIZE', cast_type=int)
        }
    )
    score = evaluator(questions, answers, elapsed_time)
    
    if do_log_wandb:
        wandb.run.log(score)
        wandb.finish()


if __name__ == '__main__':
    run_evaluation()