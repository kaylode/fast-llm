import vllm
import pandas as pd
import time 
import os 
import os.path as osp
import shutil
import subprocess
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from typing import *
from .dataloader import get_dataloader
from .config import ExperimentConfig
from .convert_hf_to_gguf import convert_hf_to_gguf


def initialize_llm(model_path, tokenizer_path):
    print(f"Initializing vLLM with model: {model_path} and tokenizer: {tokenizer_path}")
    if "gemma" in model_path.lower():
        raise NotImplementedError("GEMMA models are not supported in this setup.")
        return vllm.LLM(
            model_path,
            gpu_memory_utilization=0.9, 
            tokenizer=tokenizer_path,
            dtype="float32", 
            enable_prefix_caching=True,
            # enforce_eager=True,
            max_model_len=8192,
            # speculative_config={
            #     "method": "ngram",
            #     "num_speculative_tokens": 5,
            #     "prompt_lookup_max": 4,
            # },
            max_num_seqs=4,
            # kv_cache_dtype="fp8", # CANNOT USE FP8 WITH GEMMA NOW
            enable_chunked_prefill=True,
            max_num_batched_tokens=8192,
        )
    else:
        return vllm.LLM(
            model_path,
            gpu_memory_utilization=0.9, 
            tokenizer=tokenizer_path,
            dtype="half", 
            enable_prefix_caching=True,
            max_model_len=8192,
            max_num_seqs=8,
            enforce_eager=True,
            kv_cache_dtype="fp8",
            enable_chunked_prefill=True,
            max_num_batched_tokens=8192,
        )

def cache2pretrained(model_name: str, cache_dir: str, hf_saved_model: str):
    import os
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_name,
        cache_dir=cache_dir
    )
    model_init_kwargs = dict(
        pretrained_model_name_or_path=model_name,
        cache_dir=cache_dir,
        dtype=torch.float32
    )
    model = AutoModelForCausalLM.from_pretrained(**model_init_kwargs)
    os.makedirs(hf_saved_model, exist_ok=True)
    tokenizer.save_pretrained(hf_saved_model)
    model.save_pretrained(hf_saved_model)
    os.environ["TOKENIZERS_PARALLELISM"] = "true"

def prep_model(model_name: str, cache_dir: str, hf_saved_dir: str = './exported/'):
    model_name_stem = model_name.split('/')[-1]
    hf_saved_model = f'{hf_saved_dir}/{model_name_stem}'
    cache2pretrained(model_name=model_name, cache_dir=cache_dir, hf_saved_model=hf_saved_model)
    saved_gguf_stem = f"{model_name_stem}"
    gguf_file = f'{hf_saved_dir}/{model_name_stem}/{saved_gguf_stem}.gguf'
    print(f"Converting model to GGUF format, saving to {gguf_file} ...")

    convert_hf_to_gguf(
        model_path=hf_saved_model,
        outfile=gguf_file,
        outtype='f32',
        split_max_size='50G'
    )
    return gguf_file, saved_gguf_stem

def quantize_model(gguf_file: str, quantization_type: str):
    
    # recommend: Q8_0 | Q6_K, Q5_K_M | Q4_K_M Q4_K_S
    out_gguf_file = gguf_file.replace('.gguf', f'_{quantization_type}.gguf')
    print(f"Quantizing GGUF model {gguf_file} to {quantization_type}, saving to {out_gguf_file} ...")
    subprocess.run(
        f"llamafile-quantize --leave-output-tensor {gguf_file} {out_gguf_file} {quantization_type}",
        shell=True, check=True
    )
    saved_gguf_stem = out_gguf_file.split('/')[-1].replace('.gguf', '')
    return out_gguf_file, saved_gguf_stem


def vllm_setup(config):
    cache_dir = config.MODEL_CACHE_DIR
    src_cache_dir = config.SRC_CACHE_DIR
    
    print("Setup binaries...", flush=True)
    print("Source cache dir:", src_cache_dir, flush=True)
    cosmos_src = osp.join(src_cache_dir, "inferencePipeline/cosmos")
    llamafile_src = osp.join(src_cache_dir, "inferencePipeline/llamafile-0.9.3")
    cosmos_tmp = "/tmp/cosmos"
    llamafile_tmp = "/tmp/llamafile-0.9.3"
    for src, dst in [(cosmos_src, cosmos_tmp), (llamafile_src, llamafile_tmp)]:
        print(f"Copying from {src} to {dst} ...", flush=True)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        
    print("Granting execute permissions...", flush=True)
    # 2. chmod tất cả file trong 2 folder ra /tmp
    for folder in [cosmos_tmp, llamafile_tmp]:
        for root, dirs, files in os.walk(folder):
            for file in files:
                os.chmod(os.path.join(root, file), 0o755)
    # 3. Thêm vào PATH
    os.environ["PATH"] += os.pathsep + cosmos_tmp + os.pathsep + os.path.join(llamafile_tmp, "bin")
    # print("Updated PATH:", os.environ["PATH"], flush=True)
    
    print("Preparing models...", flush=True)

    for model_dict in config.MODEL_LIST:
        model_name = model_dict['MODEL_NAME']
        model_stem = model_name.split('/')[-1]
        expected_output_gguf = model_stem + f'_{model_dict["GGUF_Q"]}.gguf'
        expected_output_gguf_q = os.path.join(src_cache_dir, 'exported/', model_stem, expected_output_gguf)
        if osp.exists(model_dict.get('GGUF_FILE', '')):
            print(f"Using provided GGUF file {model_dict['GGUF_FILE']}, skipping conversion.")
            gguf_file = model_dict['GGUF_FILE']
        elif osp.exists(expected_output_gguf_q):
            gguf_file = expected_output_gguf_q
            print(f"Found existing GGUF file {gguf_file}, skipping conversion.")
        else:
            print(f"Loading model `{model_name}` from cache dir `{cache_dir}`")    
            print("No GGUF file provided, converting from HuggingFace to GGUF format...")
            gguf_file, _ = prep_model(model_name=model_name, cache_dir=cache_dir, hf_saved_dir=os.path.join(src_cache_dir, 'exported/'))
            gguf_file, _ = quantize_model(gguf_file, model_dict['GGUF_Q'])
        model_dict['GGUF_FILE'] = gguf_file
    
    print(config.MODEL_LIST)
    vllm_info = config.MODEL_LIST[0] #HARDCODED
    model_path = vllm_info['GGUF_FILE']
    tokenizer_path = os.path.dirname(os.path.realpath(model_path))
    return model_path, tokenizer_path
    # return initialize_llm(model_path, tokenizer_path)

def get_sampling_params():
    return vllm.SamplingParams(
        n=1,  # Number of output sequences to return for each prompt.
        top_p=0.9,  # Float that controls the cumulative probability of the top tokens to consider.
        temperature=0,  # randomness of the sampling
        seed=777, # Seed for reprodicibility
        skip_special_tokens=True,  # Whether to skip special tokens in the output.
        max_tokens=100,  # Maximum number of tokens to generate for each prompt.
    )

def _prepare_prompts(csv_path, tokenizer):
    df = pd.read_csv(csv_path)
    df = df[["questionID", "question"]]
    all_prompts = df["question"].tolist()
    chat_prompts = [[
        {"role": "system", "content": "You are ChatGPT, an AI assistant. Answer as concisely as possible"}, 
        {"role": "user", "content": f'/nothink {prompt}'}] 
        for prompt in all_prompts
    ]
    prompts = [tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True) for prompt in chat_prompts]
    return prompts

def _run_inference(llm, prompts, sampling_params):
    start_time = time.perf_counter()
    responses = llm.generate(prompts, sampling_params=sampling_params, use_tqdm = True)
    end_time = time.perf_counter()
    return responses, start_time, end_time

def _calculate_metrics(responses, start_time, end_time):
    # import pdb; pdb.set_trace()
    text_responses = [response.outputs[0].text for response in responses]
    tokens_generated = sum([len(response.split(' ')) for response in text_responses])
    print("Tokens per second:", tokens_generated / (end_time - start_time))
    return text_responses

def test_vllm(config, llm, samples=3):
    csv_path = osp.join(config.SRC_CACHE_DIR, 'inferencePipeline/questions_1611.csv')
    print("LLM setup completed.", flush=True)
    sampling_params = get_sampling_params()
    tokenizer = llm.get_tokenizer()
    prompts = _prepare_prompts(csv_path, tokenizer)[:samples]
    print("Starting inference...", flush=True)
    responses, start_time, end_time = _run_inference(llm, prompts, sampling_params)
    
    _calculate_metrics(responses, start_time, end_time)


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

            # if subject == 'algebra':
            #     for qid in batch_questionIDs:
            #         results.append({
            #                 'questionID': qid,
            #                 'answer': ''
            #             })
            #     continue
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


if __name__ == "__main__":
    test_vllm()
