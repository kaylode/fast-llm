# ******************************************************************************
# Copyright (c) 2025 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************
import os
def _compact_cpu_list(cpus):
    """Convert a sorted list of CPU ids to a compact range string, e.g., [0,1,2,4,6,7] -> '0-2,4,6-7'."""
    if not cpus:
        return ""
    ranges = []
    start = prev = cpus[0]
    for c in cpus[1:]:
        if c == prev + 1:
            prev = c
            continue
        # flush previous range
        ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
        start = prev = c
    ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ",".join(ranges)

# Detect CPUs available to this process (respecting cgroup/affinity) and set LIBXSMM accordingly
try:
    available_cpus = sorted(list(os.sched_getaffinity(0)))
except AttributeError:
    # Fallback if sched_getaffinity is not available
    import psutil as _ps
    n = _ps.cpu_count(logical=True) or 1
    available_cpus = list(range(n))

os.environ["LIBXSMM_CPU_LIST"] = _compact_cpu_list(available_cpus)
print ("LIBXSMM_CPU_LIST:", os.environ["LIBXSMM_CPU_LIST"])

import multiprocessing as mp
from transformers import (
    AutoTokenizer,
)
import torch
from pace.llm import (
    LLMModel,
    SamplingConfig,
    KVCacheType,
    LLMOperatorType,
    LLMBackendType,
    OperatorConfig,
    PardSpecDecodeConfig,
)
import time
from pace.utils.worker import Worker, MultipleProcesses
import psutil
import argparse
from pace.utils.logging import PACE_INFO, PACE_DEBUG, suppress_logging
import random
import numpy as np

def decode_outputs(tokenizer, output_ids):
    """
    Decode outputs using the tokenizer and print them.
    """
    return tokenizer.decode(output_ids, skip_special_tokens=True)

seed = 123

from pace_dataset import HuaweiInferenceDataset

class LLMWorker(Worker):
    """
    A specialized Worker for handling LLM (Large Language Models) tasks.

    Attributes:
        model: The language model used for inference.
        tokenizer: Tokenizer for processing input text.
    """

    def __init__(
        self, w_id, cores_list, init_func, init_args, target_func, target_args
    ):
        """
        self._initialize(
            w_id,
            cores_list,
            self.init_model,
            init_args,
            self.run_model,
            target_args,
        )
        """
        super().__init__(
            w_id,
            cores_list,
            self.init_model,
            init_args,
            self.run_model,
            target_args,
        )

    def init_model(
        self,
        model_name,
        pard_model_name,
        questions,
    ):
        """
        Initializes the language model and tokenizer.
        """
        opconfig = OperatorConfig(
            **{
                LLMOperatorType.Norm: LLMBackendType.NATIVE,
                LLMOperatorType.QKVProjection: LLMBackendType.TPP,
                LLMOperatorType.Attention: LLMBackendType.JIT,
                LLMOperatorType.OutProjection: LLMBackendType.TPP,
                LLMOperatorType.MLP: LLMBackendType.TPP,
                LLMOperatorType.LMHead: LLMBackendType.NATIVE,
            }
        )

        model_type = "llama3"
        if "llama3" in model_name or "Llama-3" in model_name:
            model_type = "llama3"
        elif ("r1" in model_name) or ("R1" in model_name):
            model_type = "r1"
        elif "qwen" in model_name or "Qwen" in model_name:
            model_type = "qwen"

        kv_cache_type = KVCacheType.BMC

        self.model = LLMModel(
            model_name,
            # dtype=torch.bfloat16,
            dtype=torch.float32,
            pard_config=PardSpecDecodeConfig(
                model_name_or_path=pard_model_name,
                num_speculative_tokens=12,
            ),
            kv_cache_type=kv_cache_type,
            opconfig=opconfig,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, use_fast=False, model_max_length=2048, padding_side="left"
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        # create the dataset
        self.dataset = HuaweiInferenceDataset(
            questions=questions,
            tokenizer=self.tokenizer,
            prompt_type=model_type,
            seed=seed,
        )

    def run_model(self, input_queue, output_queue, max_seq_output, min_seq_output):
        """
        Executes the language model on a given prompt and prints the result.
        """
        batch_size = 1 # THIS CODE ONLY SUPPORTS BATCH SIZE 1 FOR NOW

        gen_kwargs = {
            "max_new_tokens": max_seq_output,
            "min_new_tokens": min_seq_output,
            "do_sample": True,
            "temperature": 0.7,
            "num_beams": 1,
            "min_p": 0,
            "top_k": 20,
            "random_seed": 123,
            # "stop_strings": ["\n\n"],
        }

        sampling_config = SamplingConfig(**gen_kwargs)
        while True:
            PACE_DEBUG(f"Fetching in {self.worker_id}")
            item = input_queue.get()
            if item is None:
                PACE_DEBUG(f"Queue is empty in {self.worker_id}")
                input_queue.task_done()  # mark task as complete
                break
            PACE_DEBUG(f"Processing {item} by {self.worker_id}")
            input_ids = self.dataset.get_batch(batch_size, item * batch_size)[
                "input_ids"
            ]
            input_queue.task_done()  # mark task as complete
            # start_time = time.time_ns()
            with suppress_logging():
                outputs = self.model.generate(input_ids, sampling_config)
            answer_ids = outputs.output_token_ids[0][len(input_ids[0]):]
            answers = decode_outputs(self.tokenizer, answer_ids)
            # end_time = time.time_ns()
            # print(decode_outputs(self.tokenizer, outputs.output_token_ids), flush=True)
            # total_time = (end_time - start_time) / (1000 * 1000 * 1000)
            # if outputs.speculative_stats:
            #     time_tuple = (outputs.speculative_stats.total_speculated_tokens, total_time)
            # else:
            #     time_tuple = (outputs.output_token_ids.shape[1] - input_ids.shape[1], total_time)
            output_queue.put(answers)


class LLMMultipleProcesses(MultipleProcesses):
    """
    Manages multiple LLMWorker instances across specified processes and cores for
    handling large language models.

    Attributes:
        workers: List of LLMWorker instances.
    """

    def __init__(
        self,
        workers: list,
    ):
        super().__init__(workers)


def init_instances(model_name, pard_model_name, num_of_instances, questions):
    """
    Initialize multiple LLM instances across available cores.
    
    Args:
        model_name: Path to the main model
        pard_model_name: Path to the PARD model for speculative decoding
        num_of_instances: Number of instances to create
        questions: List of questions for the dataset
    
    Returns:
        dict: Contains 'cores_info' and 'init_args' for worker creation
    """
    # Get the number of physical cores
    physical_cores = psutil.cpu_count(logical=False)

    # Get the set of CPUs we can actually use in this container/process
    try:
        allowed_cpus = sorted(list(os.sched_getaffinity(0)))
    except AttributeError:
        nlog = psutil.cpu_count(logical=True) or 1
        allowed_cpus = list(range(nlog))

    total_cores = len(allowed_cpus)
    print(f"Physical cores: {physical_cores}, Allowed CPUs: {allowed_cpus}")

    # Prepare initialization arguments for each worker
    init_arg_list = []
    for i in range(num_of_instances):
        init_arg_list.append(
            (
                model_name,
                pard_model_name,
                questions
            )
        )

    # Distribute cores across instances
    cores_per_instance = max(1, total_cores // max(1, num_of_instances))
    start_core = 0
    cores_list_per_instance = []
    
    for i in range(num_of_instances):
        # For the last instance, take all remaining cores to avoid dropping extras
        if i == num_of_instances - 1:
            end_core = total_cores
        else:
            end_core = min(total_cores, start_core + cores_per_instance)
        cores_list = allowed_cpus[start_core:end_core]
        if not cores_list:
            # If no cores left (more instances than cores), assign at least the first available core
            cores_list = [allowed_cpus[i % total_cores]]
        start_core = end_core
        cores_list_per_instance.append(cores_list)

    return {
        'num_instances': num_of_instances,
        'cores_list': cores_list_per_instance,
        'init_args': init_arg_list
    }


def generate(instance_config, questions, max_new_tokens=256, min_new_tokens=3):
    """
    Generate answers for the given questions using initialized instances.
    
    Args:
        instance_config: Configuration dict from init_instances
        questions: List of questions to generate answers for
        max_new_tokens: Maximum number of tokens to generate
        min_new_tokens: Minimum number of tokens to generate
    
    Returns:
        list: List of generated answers
    """
    num_of_questions = len(questions)
    num_of_instances = instance_config['num_instances']
    
    # Create queues for task distribution and result collection
    ip_queue = mp.JoinableQueue()
    op_queue = mp.Queue()
    
    # Distribute questions to the queue
    for i in range(num_of_questions):
        ip_queue.put(i)

    # Add termination signals
    for i in range(num_of_instances):
        ip_queue.put(None)

    # Create workers with full arguments
    workers = []
    for i in range(num_of_instances):
        workers.append(
            LLMWorker(
                i,
                instance_config['cores_list'][i],
                None,
                instance_config['init_args'][i],
                None,
                (ip_queue, op_queue, max_new_tokens, min_new_tokens),
            )
        )

    # Create multi-process manager and start generation
    mul_proc = LLMMultipleProcesses(workers)
    mul_proc.run()
    mul_proc.join()
    ip_queue.join()

    op_queue.put(None)

    # Collect results
    total_tokens_gen = 0
    answers = []

    while True:
        item = op_queue.get()
        if item is None:
            break
        print(item)
        print("-----------------------")
        answers.append(item)
    return answers


def main():
    # Define default arguments as a dictionary
    default_args = {
        "model_name": "/app/models/Qwen3-4B",
        "pard_model_name": "/app/models/PARD-Qwen3-0.6B",
        "instance_count": "2",
        "max_new_tokens": "256",
        "min_new_tokens": "3",
    }
    import pandas as pd 

    df = pd.read_csv('/app/src/inferencePipeline/sample_data.csv')
    questions = df['prompt'].tolist()[:20]
    print(questions[:3])
    
    # Convert dictionary to namespace
    args = argparse.Namespace(**default_args)

    model_name = args.model_name
    pard_model_name = args.pard_model_name
    num_of_instances = int(args.instance_count)
    max_new_tokens = int(args.max_new_tokens)
    min_new_tokens = int(args.min_new_tokens)

    # Step 1: Initialize instances configuration
    PACE_INFO("Preparing LLM instances configuration...")
    instance_config = init_instances(model_name, pard_model_name, num_of_instances, questions)
    PACE_INFO(f"Configuration ready for {num_of_instances} instances")

    # Step 2: Generate answers
    PACE_INFO("Generating answers...")
    start = time.perf_counter()
    answers = generate(instance_config, questions, max_new_tokens, min_new_tokens)
    end = time.perf_counter()
    PACE_INFO("Generation completed")
    total_tokens_gen = sum([len(ans.split()) for ans in answers])

    PACE_INFO(f"Total tokens: {total_tokens_gen}")
    PACE_INFO(f"Time taken: {end - start} seconds")
    PACE_INFO(f"Throughput: {total_tokens_gen / (end - start)} tokens/sec")

if __name__ == "__main__":
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    mp.set_start_method("spawn")
    main()