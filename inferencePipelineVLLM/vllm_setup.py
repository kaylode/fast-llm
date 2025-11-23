import vllm
import torch
from typing import *
from .dataloader import get_dataloader
from .config import ExperimentConfig

# TODO: add warmup

def get_vllm_model(config:ExperimentConfig, i) -> vllm.LLM:
    llm = vllm.LLM(
        config.MODEL_LIST[i]['GGUF_FILE'],
        gpu_memory_utilization=0.9, 
        tokenizer=config.MODEL_LIST[i]['TOKENIZER_PATH'],
        dtype="half", 
        enable_prefix_caching=True,
        # enforce_eager=True,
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
        subject: get_dataloader(questions_by_subject[subject], tokenizer, config, subject=subject)
        for subject in questions_by_subject
    }

    results = []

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
                results.append({
                    'questionID': qid,
                    'answer': response
                })

    if config.SORT_QUESTIONS:
        # restore original order
        results = sorted(results, key=lambda x: original_order[x['questionID']])

    return results



def run_batch(model, questions: List[str],  router_config) -> List[str]:

    sampling_params = vllm.SamplingParams(
        n=1,  # Number of output sequences to return for each prompt.
        top_p=0.9,  # Float that controls the cumulative probability of the top tokens to consider.
        temperature=0,  # randomness of the sampling
        seed=777, # Seed for reprodicibility
        skip_special_tokens=True,  # Whether to skip special tokens in the output.
        max_tokens=router_config.MAX_NEW_TOKENS,  # Maximum number of tokens to generate for each prompt.
    )

    # start_time = time.perf_counter()
    responses = model.generate(questions, sampling_params=sampling_params, use_tqdm = True)
    
    # end_time = time.perf_counter()
    responses = [response.outputs[0].text for response in responses]
    responses = [
        i.replace('<end_of_turn>', '').strip().replace('<think>', '').replace('</think>', '').strip()
        for i in responses
    ]
    
    # tokens_generated = sum([len(response.split(' ')) for response in responses])
    # print("Tokens per second:", tokens_generated / (end_time - start_time))

    return responses
