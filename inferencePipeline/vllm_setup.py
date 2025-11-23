import vllm
import torch
from typing import *
from .dataloader import get_dataloader
from .config import ExperimentConfig
from .coding import solve_math_question_using_code

# TODO: add warmup

def get_vllm_model(config:ExperimentConfig, i) -> vllm.LLM:
    llm = vllm.LLM(
        config.MODEL_LIST[i]['GGUF_FILE'],
        gpu_memory_utilization=0.9, 
        tokenizer=config.MODEL_LIST[i]['TOKENIZER_PATH'],
        dtype="half", 
        enable_prefix_caching=True,
        disable_log_stats=True,  # Monitor performance
        # swap_space=4,  # GB of CPU swap space per GPU
        enable_prefix_caching=True,
        enforce_eager=True,
        max_model_len=8192,
        # speculative_config={
        #     "method": "ngram",
        #     "num_speculative_tokens": 5,
        #     "prompt_lookup_max": 4,
        # },
        max_num_seqs=config.Routers.BATCH_SIZE,
        kv_cache_dtype="fp8",
        enable_chunked_prefill=True,
        max_num_batched_tokens=8192,
    )

    return llm



def vllm_call(model, questions: List[Dict], config: ExperimentConfig) -> List[Dict]:

    model_name = config.MODEL_LIST[0]['MODEL_NAME']
    if 'Qwen' in model_name:
        no_think = True
    else:
        no_think = False

    # For sorting, keep track of original order
    original_order = {q['questionID']: idx for idx, q in enumerate(questions)}

    # Group questions by subject, create a Dataloader for each subject
    questions_by_subject = {}
    for q in questions:
        if 'topic' in q:
            subject = q['topic']
        else:
            subject = q.get('subject', 'general')

        if subject not in questions_by_subject:
            questions_by_subject[subject] = []
        questions_by_subject[subject].append(q)

    tokenizer = model.get_tokenizer()
    dataloaders = {
        subject: get_dataloader(
            questions_by_subject[subject], 
            tokenizer, config, subject=subject,
            use_python_code=config.Routers.Math.USE_PYTHON_CODE if subject in ['math', 'algebra'] else False,
            no_think=no_think
        )
        for subject in questions_by_subject
    }

    results = []
    remaining_questions = []

    for subject, dataloader in dataloaders.items():
        for batch in dataloader:
            batch_questions = batch['prompt_template']
            batch_questionIDs = batch['questionID']

            if isinstance(batch_questionIDs, torch.Tensor):
                batch_questionIDs = batch_questionIDs.tolist()

            # Run inference on the batch
            responses = run_batch(
                model=model,  # Assuming single model for simplicity
                questions=batch_questions,
                router_config=ExperimentConfig.get_topic_router_config(subject)
            )
            # Collect results
            for qid, response in zip(batch_questionIDs, responses):
                answer = response['answer']
                if answer is None or answer.strip() == "":
                    remaining_questions.append(qid)
                    continue
                res = {
                    'questionID': qid,
                    'answer': answer
                }
                if 'python_code' in response:
                    res['python_code'] = response['python_code']
                if 'code_exec_error' in response:
                    res['code_exec_error'] = response['code_exec_error']
                results.append(res)

    # Handle remaining questions with code execution if needed
    print("Checking for remaining questions needing code execution...Number of remaining questions:", len(remaining_questions))
    if len(remaining_questions) > 0:
        remaining_dataloader = get_dataloader(
            [q for q in questions if q['questionID'] in remaining_questions],
            tokenizer, config, subject='math', use_python_code=False,
            no_think=no_think
        )

        for batch in remaining_dataloader:
            batch_questions = batch['prompt_template']
            batch_questionIDs = batch['questionID']
            if isinstance(batch_questionIDs, torch.Tensor):
                batch_questionIDs = batch_questionIDs.tolist()
            # Run inference on the batch
            responses = run_batch(
                model=model,  # Assuming single model for simplicity
                questions=batch_questions,
                router_config=ExperimentConfig.get_topic_router_config(subject)
            )
       
            # Collect results
            for qid, response in zip(batch_questionIDs, responses):
                answer = response['answer']

                res = {
                    'questionID': qid,
                    'answer': answer
                }
                if 'python_code' in response:
                    res['python_code'] = response['python_code']
                if 'code_exec_error' in response:
                    res['code_exec_error'] = response['code_exec_error']
                results.append(res)

    assert len(results) == len(questions), "Some questions were not answered."

    if config.SORT_QUESTIONS:
        # restore original order
        results = sorted(results, key=lambda x: original_order[x['questionID']])

    return results



def run_batch(model, questions: List[str],  router_config) -> Dict[str, Any]:
    if getattr(router_config, 'USE_PYTHON_CODE', False):
        max_new_tokens = router_config.MAX_NEW_TOKENS_PYTHON
    else:
        max_new_tokens = router_config.MAX_NEW_TOKENS

    sampling_params = vllm.SamplingParams(
        n=1,  # Number of output sequences to return for each prompt.
        top_p=0.9,  # Float that controls the cumulative probability of the top tokens to consider.
        temperature=0,  # randomness of the sampling
        seed=777, # Seed for reprodicibility
        skip_special_tokens=True,  # Whether to skip special tokens in the output.
        max_tokens=max_new_tokens,  # Maximum number of tokens to generate for each prompt.
    )

    # Normal inference
    responses = model.generate(questions, sampling_params=sampling_params, use_tqdm = False)
    responses = [response.outputs[0].text for response in responses]
    responses = [
        i.replace('<end_of_turn>', '').strip().replace('<think>', '').replace('</think>', '').strip()
        for i in responses
    ]

    if getattr(router_config, 'USE_PYTHON_CODE', False):
        # Solve using code execution
        code_answers = solve_math_question_using_code(
            responses=responses
        )
        # Extract only the answers
        responses = [ans[0] for ans in code_answers]
        responses = [
            i if i is not None and i.strip() != "" else None for i in responses 
        ]

    final_result = []

    for i, response in enumerate(responses):
        res = {
            'answer': response
        }
        if getattr(router_config, 'USE_PYTHON_CODE', False):
            res['python_code'] = code_answers[i][2]
            res['code_exec_error'] = code_answers[i][1]
        final_result.append(res)
        
    # tokens_generated = sum([len(response.split(' ')) for response in responses])
    # print("Tokens per second:", tokens_generated / (end_time - start_time))

    return final_result
