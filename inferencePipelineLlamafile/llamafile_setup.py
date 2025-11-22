import threading
from typing import *
import shutil
import os
import os.path as osp
import torch
import subprocess
import time
import requests
import logging
logging.getLogger("openai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
from transformers import AutoTokenizer, AutoModelForCausalLM
from .convert_hf_to_gguf import convert_hf_to_gguf
from .coding import solve_math_question_using_code
from .config import ExperimentConfig
import random

def cache2pretrained(model_name: str, cache_dir: str, hf_saved_model: str):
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

def llamafile_setup(config: ExperimentConfig):

    """
    TODO: Need to loop through instance list to convert to GGUFs,
    currently hardcoded for single model 
    """
    cache_dir = config.MODEL_CACHE_DIR
    src_cache_dir = config.SRC_CACHE_DIR
    
   
    cosmos_src = osp.join(src_cache_dir, "inferencePipeline/cosmos")
    llamafile_src = osp.join(src_cache_dir, "inferencePipeline/llamafile-0.9.3")
    cosmos_tmp = "/tmp/cosmos"
    llamafile_tmp = "/tmp/llamafile-0.9.3"
    for src, dst in [(cosmos_src, cosmos_tmp), (llamafile_src, llamafile_tmp)]:
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    # 2. chmod tất cả file trong 2 folder ra /tmp
    for folder in [cosmos_tmp, llamafile_tmp]:
        for root, dirs, files in os.walk(folder):
            for file in files:
                os.chmod(os.path.join(root, file), 0o755)
    # 3. Thêm vào PATH
    os.environ["PATH"] += os.pathsep + cosmos_tmp + os.pathsep + os.path.join(llamafile_tmp, "bin")
    # print("Updated PATH:", os.environ["PATH"], flush=True)
    


    for model_dict in config.MODEL_LIST:
        model_name = model_dict['MODEL_NAME']
        model_stem = model_name.split('/')[-1]
        expected_output_gguf = model_stem + f'_{model_dict["GGUF_Q"]}.gguf'
        expected_output_gguf = os.path.join('./exported/', model_stem, expected_output_gguf)
        if osp.exists(model_dict.get('GGUF_FILE', '')):
            gguf_file = model_dict['GGUF_FILE']
        elif osp.exists(expected_output_gguf):
            gguf_file = expected_output_gguf
            print(f"Found existing GGUF file {gguf_file}, skipping conversion.")
        else:
            print(f"Loading model `{model_name}` from cache dir `{cache_dir}`")    
            print("No GGUF file provided, converting from HuggingFace to GGUF format...")
            gguf_file, _ = prep_model(model_name=model_name, cache_dir=cache_dir, hf_saved_dir=f'./exported/')
            gguf_file, _ = quantize_model(gguf_file, model_dict['GGUF_Q'])
        model_dict['GGUF_FILE'] = gguf_file
    print(config.MODEL_LIST)
    
    for model_dict in config.MODEL_LIST:
        saved_gguf_stem = model_dict['GGUF_FILE'].split('/')[-1].replace('.gguf', '')
        if osp.exists(f'./{saved_gguf_stem}.llamafile'):
            print(f"Found existing LlamaFile executable ./{saved_gguf_stem}.llamafile, skipping conversion.")
        else:
            print(f"Converting GGUF model {model_dict['GGUF_FILE']} to LlamaFile executable ...")
            subprocess.run(f"llamafile-convert {model_dict['GGUF_FILE']}", shell=True, check=True)
        os.chmod(f'./{saved_gguf_stem}.llamafile', 0o755)
        model_dict['LLAMAFILE'] = f'./{saved_gguf_stem}.llamafile'
    logdir = src_cache_dir
    print('--- Starting LlamaFile server ---')
    log_files = []
    processes = []

    i = 0
    config.PORT_TO_MODEL = {}
    for model_dict in config.MODEL_LIST:

        for port in model_dict['PORTS']:
            config.PORT_TO_MODEL[port] = model_dict['MODEL_NAME']

            log_filename = f"llamafile_server_{port}.log"
            log_path = os.path.join(logdir, log_filename)
            
            # Mở file log riêng cho từng instance
            f = open(log_path, "w")
            log_files.append(f)

            LLAMAFILE_FLAGS = model_dict['LLAMAFILE_FLAGS']
            # Đảm bảo LLAMAFILE_FLAGS của bạn ĐÃ bao gồm -t (số thread chia nhỏ)
            # Ví dụ: Nếu máy 32 core, chạy 4 instance thì set -t 8 trong flags
            cmd = f"./{model_dict['LLAMAFILE']} {LLAMAFILE_FLAGS} --port {port}"
            
            print(f" -> Starting Instance {i+1} on port {port} (Log: {log_filename}) with flags: {LLAMAFILE_FLAGS}")
            
            process = subprocess.Popen(
                cmd,
                shell=True,
                executable="/bin/bash",
                stdout=f,
                stderr=f,
                preexec_fn=os.setsid 
            )
            processes.append(process)
            i+=1
            time.sleep(5)  # wait a bit before starting next model

    print("--- LlamaFile server process started, waiting for it to be ready... ---")
    # threading.Thread(target=start_server, daemon=True).start()
    time.sleep(20)

    # check process is running
    status = all(p.poll() is None for p in processes)
    print("server is running", status)
    return status, processes


def run_prompt(
        port:int, 
        router_config,
        prompt: dict, 
        model_name:str, max_question_tokens: int, 
        completion_request_timeout: int=60,
    ):

    system_prompt=router_config.SYSTEM_PROMPT
    default_answer=router_config.DEFAULT_ANSWER
    max_new_tokens=router_config.MAX_NEW_TOKENS
    use_python_code = getattr(router_config, 'USE_PYTHON_CODE', False)
    
    answer = {
        "questionID": prompt['questionID'],
    }
    try:

        topic = prompt.get("topic", "general")
        answer['topic'] = topic

        terminate_early = False
        # If math, try code execution first
        if topic in ['math', 'algebra'] and use_python_code:
            math_answer, code_exec_error, python_code = solve_math_question_using_code(
                router_config.PYTHON_SYSTEM_PROMPT, 
                router_config.PYTHON_PROMPT, 
                prompt['question'], port,
                model_name=model_name,
                max_new_tokens=max_new_tokens,
                max_completion_timeout=completion_request_timeout
            )
            if code_exec_error is None and math_answer is not None and math_answer != -1 and math_answer != '':
                output_text = math_answer
                terminate_early = True
            answer['python_code'] = python_code
            answer['code_exec_error'] = code_exec_error

        if not terminate_early:

            if len(prompt['question'].split()) > max_question_tokens:
                prompt_text = ' '.join(prompt['question'].split()[:max_question_tokens])
            else:
                prompt_text = prompt['question']
            
            if model_name.startswith('Qwen'):
                # disable thinking
                prompt_text = '/no_think ' + prompt_text
            else:
                prompt_text = prompt_text    

            # disable thinking
            data_json = {
                'messages':[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt_text}
                ],
                "model": "LLaMA_CPP",
                "stream": False,
                "n_predict": max_new_tokens,
                'max_tokens': max_new_tokens,
                'max_completion_tokens': max_new_tokens,
                "cache_prompt": True,
                'temperature': 0.0,
                'top_k': 1,
                'min_p': 0.1,
            }
            completion = requests.post(
                url=f"http://localhost:{port}/v1/chat/completions",
                headers={"Content-Type": "application/json"},
                json=data_json,
                timeout=completion_request_timeout
            )
            output_text = completion.json()['choices'][0]['message']['content'].strip()
            output_text = output_text.replace('<end_of_turn>', '').strip()
            output_text = output_text.replace('<think>', '').replace('</think>', '').strip()
        answer["answer"] = output_text
    
    except Exception as e:
        # timeout hoặc lỗi -> trả placeholder
        output_text = default_answer if default_answer != '' else "[ERROR] Exception during inference: " + str(e)

        answer = {
            "questionID": prompt['questionID'],
            "error": str(e),
            "answer": output_text,
            'topic': prompt.get("topic", "general"),
        }
    
    return answer

def get_topic_router_config(topic: str, config: ExperimentConfig):
    topic = topic.lower()
    if topic == 'math' or topic == 'algebra':
        return config.Routers.Math
    elif topic == 'geography':
        return config.Routers.Geography
    elif topic == 'history':
        return config.Routers.History
    elif topic == 'chinese':
        return config.Routers.Chinese
    else:
        return config.Routers.Default


def llamafile_call(questions: list[dict], config: ExperimentConfig):
    mapping_indices = {
        i: q['questionID'] for i, q in enumerate(questions)
    }
    future_timeout = config.PROCESS_REQUEST_TIMEOUT 
    results = [None] * len(questions)
    
    progress_bar = tqdm(total=len(questions), desc="Processing questions", position=0, leave=True)
    lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=config.Routers.N_WORKERS) as executor:
        futures = {}
        
        # --- Round-Robin ---
        for i, p in enumerate(questions):

            router_config = get_topic_router_config(p.get('topic', 'default'), config)
            assigned_port = random.choice(router_config.PORTS) #TODO: change to load balance
            model_name = config.PORT_TO_MODEL[assigned_port]
            
            # Submit task 
            future = executor.submit(run_prompt, 
                port=assigned_port,
                router_config=router_config,
                prompt=p,
                model_name=model_name,
                max_question_tokens=config.MAX_QUESTION_TOKENS,
                completion_request_timeout=config.COMPLETION_REQUEST_TIMEOUT,
            )
            futures[future] = i
        # ------------------------------------------------

        for future in as_completed(futures):
            i = futures[future]
            try:
                res = future.result(timeout=future_timeout)
            except TimeoutError:
                res = {
                    "questionID": questions[i]["questionID"],
                    "error": "Timeout",
                    "answer": config.Routers.Default.DEFAULT_ANSWER,
                }
                    
            except Exception as e:
                res = {
                    "questionID": questions[i]["questionID"],
                    "error": str(e),
                    "answer": config.Routers.Default.DEFAULT_ANSWER,
                }

            with lock:
                results[i] = res
                progress_bar.update(1)
                
    progress_bar.close()

    final_results = []
    for i, r in enumerate(results):
        if r is None:
            r = {
                "questionID": mapping_indices[i],
                "error": "No response",
                "answer": config.Routers.Default.DEFAULT_ANSWER,
            }
        final_results.append(r)
        print(r, flush=True)

    return final_results


def test_llamacall_chinese(config):

    system_prompt = config.Routers.Chinese.SYSTEM_PROMPT
    prompt_text = "请用中文简要介绍一下人工智能的发展历史。"
    port = config.Routers.Chinese.PORTS[0]
    max_new_tokens = config.Routers.Chinese.MAX_NEW_TOKENS
    completion_request_timeout = config.COMPLETION_REQUEST_TIMEOUT

     # disable thinking
    data_json = {
        'messages':[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt_text}
        ],
        "model": "LLaMA_CPP",
        "stream": False,
        "n_predict": max_new_tokens,
        'max_tokens': max_new_tokens,
        'max_completion_tokens': max_new_tokens,
        "cache_prompt": True,
        'temperature': 0.0,
        'top_k': 1,
        'min_p': 0.1,
    }
    completion = requests.post(
        url=f"http://localhost:{port}/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        json=data_json,
        timeout=completion_request_timeout
    )
    output_text = completion.json()['choices'][0]['message']['content'].strip()
    output_text = output_text.replace('<end_of_turn>', '').strip()
    output_text = output_text.replace('<think>', '').replace('</think>', '').strip()



def test_llamacall(config):

    system_prompt = config.Routers.History.SYSTEM_PROMPT
    prompt_text = """Which of the following is archaeologica
l evidence of social stratification and inequality?\nChoose from
 list below: \n\tA. Burials without exotic grave goods also cont
ain bones indicating that they engaged in less strenuous labor.\
n\tB. Burials with exotic grave goods also contain bones indicat
ing that they engaged in less strenuous labor.\n\tC. Burials all
 contain equal amounts of exotic grave goods, but some are more 
impressive than others.\n\tD. Burials contain bones indicating t
hat people were segregated based on gender, stature, and persona
l capabilities, including artistic abilities."""
    port = config.Routers.History.PORTS[0]
    max_new_tokens = config.Routers.History.MAX_NEW_TOKENS
    completion_request_timeout = config.COMPLETION_REQUEST_TIMEOUT

     # disable thinking
    data_json = {
        'messages':[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt_text}
        ],
        "model": "LLaMA_CPP",
        "stream": False,
        "n_predict": max_new_tokens,
        'max_tokens': max_new_tokens,
        'max_completion_tokens': max_new_tokens,
        "cache_prompt": True,
        'temperature': 0.0,
        'top_k': 1,
        'min_p': 0.1,
    }
    print(port)
    print(data_json)
    completion = requests.post(
        url=f"http://localhost:{port}/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        json=data_json,
        # timeout=completion_request_timeout
    )
    output_text = completion.json()['choices'][0]['message']['content'].strip()
    output_text = output_text.replace('<end_of_turn>', '').strip()
    output_text = output_text.replace('<think>', '').replace('</think>', '').strip()

if __name__ == '__main__':
    llamafile_setup()