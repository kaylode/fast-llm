from typing import *
from .llm_judge import JudgeModel
from .llm_judge_localhost import JudgeModelLocalHost
from .exact_match import ExactMatchMetric
import json
from fastllm_evaluation.utilities import save_results, calculate_total_output_tokens


class MetricEvaluation:
    def __init__(self, judge_model_name:str, judge_model_kwargs:dict={}, topic_classification:bool=False, result_folder:str=None, do_log_wandb:bool=False):
        self.metrics = {
            "exact_match": ExactMatchMetric(),
        }
        if "localhost" in judge_model_name:
            self.metrics["llm_judge_localhost"] = JudgeModelLocalHost(
                **judge_model_kwargs
            )
        else:
            self.metrics["llm_judge"] = JudgeModel(
                model_name=judge_model_name,
                **judge_model_kwargs
            )
        self.topic_classification = topic_classification
        self.result_folder = result_folder
        self.do_log_wandb = do_log_wandb

    def __call__(self, questions, answers:List[dict], elapsed_time=None, total_output_tokens=None, *args, **kwds):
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

            if self.topic_classification:
                if q_topic == a_topic or (q_topic not in ['history', 'geography', 'algebra']) or (q_topic == 'algebra' and a_topic == 'math'):
                    topic_scores.append(1)
                else:
                    topic_scores.append(0)

        json.dump(questions_answers_pairs, open(f'{self.result_folder}/answers.json', 'w'), indent=4)

        if topic_scores:
            topic_accuracy = sum(topic_scores) / len(topic_scores)
            print(f"Topic Classification Accuracy: {topic_accuracy*100:.2f}%")
            if self.do_log_wandb:
                import wandb
                wandb.run.log({'topic_classification_accuracy': topic_accuracy})

        results = {}

        inputs = []
        predictions = []
        targets = []
        ids = []
        topics = []

        for q in questions_answers_pairs:
            inputs.append(q['question'])
            ids.append(q['questionID'])
            predictions.append(q['answer'])
            targets.append(q['ground_truth'])
            if 'topic' in q:
                topics.append(q['topic'])

        if len(topics) != len(inputs):
            topics = None

        for name, metric in self.metrics.items():
            results.update(metric(predictions, targets, ids=ids, inputs=inputs, topics=topics))

        total_output_tokens = calculate_total_output_tokens(answers)

        # Log the metrics to wandb
        score = {k:v for k,v in results.items() if isinstance(v, (int, float))}
        save_results(results_out_path=f'{self.result_folder}/metrics_output.json', 
        **{
            'results': score,
            'answers': answers,
            'elapsed_time': elapsed_time,
            'total_output_tokens': total_output_tokens,
            'questions_answers_pairs': questions_answers_pairs,
            'result_folder': self.result_folder,
            'do_log_wandb': self.do_log_wandb,
            'topic_scores': topic_scores
        })

        return results