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
from fastllm_evaluation.dataloader import load_questions
from fastllm_evaluation.utilities import seed_everything



@hydra.main(version_base=None, config_path="fastllm_evaluation/configs/models", config_name="gemma3_4b")
def run_evaluation(args: DictConfig):
    # Load the inference pipeline 

    do_log_wandb = args.wandb.mode != 'offline'
    if not do_log_wandb:
        os.environ['WANDB_MODE'] = 'offline'
    else:
        wandb_project = args.wandb.project
        wandb_entity = args.wandb.entity

    model_name = args.model.name
    os.environ['MODEL_NAME'] = model_name

    print("Loading pipeline")
    pipeline = loadPipeline()

    for seed in [42]: #[0, 1234, 2025]: #, 2000, 1702]:
        seed_everything(seed)
        if args.dataset.name is not None:
            dataset_names = [args.dataset.name]
        else:
            dataset_names = ['sample', 'llm-science', 'tiny_qa_benchmark', 'georag_qa', 'pop-qa', 'sat_history']

        for dataset_name in dataset_names:
            questions = load_questions(dataset_name, num_samples=args.dataset.num_samples)

            result_folder = os.path.join(args.globals.result_folder, dataset_name, model_name.replace('/', '_'), str(seed))
            os.makedirs(result_folder, exist_ok=True)

            tags = [
                f"MODEL:{model_name}", 
                f"DATA:{dataset_name}",
                f"JUDGE:{args.judge_model.name}",
                # f"KV_CACHE:STATIC"
            ]

            if do_log_wandb:
                wandb_kwargs = {
                    "name": model_name,
                    "entity": wandb_entity,
                    "project": wandb_project,
                    "reinit": True,
                    "group": "inference",
                    "job_type": "test",
                    "tags": tags,
                    "resume": "allow",
                    "dir": osp.join(result_folder),
                }
                wandb.init(**wandb_kwargs)
                wandb.run.config.update(OmegaConf.to_container(args, resolve=True))
                wandb.run.config.update({
                    'dataset_name': dataset_name,
                    'num_samples': len(questions),
                    'seed': seed
                })

            print(f"Dataset: `{dataset_name}` - Number of questions loaded: {len(questions)}")
            print("Start inferencing")
            # Start 
            start_time = time.perf_counter() 
            answers = pipeline(questions)
            elapsed_time = time.perf_counter()- start_time

            questions_answers_pairs = []
            for q, a in zip(questions, answers):
                questions_answers_pairs.append({
                    'questionID': q['questionID'],
                    'question': q['question'],
                    'ground_truth': q.get('ground_truth', q.get('answer', '')),
                    'answer': a['answer'],
                    'tokens_per_second': a['tokens_per_second']
                })

            # json.dump(questions_answers_pairs, open(f'{result_folder}/inference_output.json', 'w'), indent=4)

            print(questions_answers_pairs)
            print(f'Total inference time: {elapsed_time:.2f} seconds')

            evaluator = MetricEvaluation()
            results = evaluator(questions_answers_pairs)

            results['num_samples'] = len(questions_answers_pairs)
            results['execution_time'] = elapsed_time
            results['execution_time_per_sample'] = elapsed_time / len(questions_answers_pairs)
            results['avg_tokens_per_second'] = sum([item['tokens_per_second'] for item in answers if item['tokens_per_second'] is not None]) / len([item for item in answers if item['tokens_per_second'] is not None])
            
            json.dump(results, open(f'{result_folder}/metrics_output.json', 'w'), indent=4)
            print("Evaluation Results:")
            print(results)

            
            # Log the metrics to wandb
            score = {k:v for k,v in results.items() if isinstance(v, (int, float))}
            if do_log_wandb:
                wandb.run.log(score)
                wandb.finish()


if __name__ == '__main__':
    run_evaluation()