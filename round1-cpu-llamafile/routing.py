import threading
from typing import *
import logging
logging.getLogger("openai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)
from typing import *
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from .config import ExperimentConfig
import random
import requests


def classify_question_topic(questions: list[dict], config: ExperimentConfig):
    """Classify the topic of each question in parallel using multiple workers"""
    results = [None] * len(questions)
    progress_bar = tqdm(total=len(questions), desc="Classifying topics", position=0, leave=True)
    num_errors = 0

    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=config.Routers.N_WORKERS) as executor:
        futures = {}

        for i, p in enumerate(questions):
            future = executor.submit(
                _classify_question_topic, 
                system_prompt=config.Routers.TopicRouting.SYSTEM_PROMPT,
                classification_prompt=config.Routers.TopicRouting.PROMPT,
                prompt=p, idx=i, config=config
            )
            futures[future] = i

        for future in as_completed(futures):
            i = futures[future]
            try:
                res = future.result(timeout=config.PROCESS_REQUEST_TIMEOUT)
            except Exception as e:
                res = {
                    "questionID": questions[i]["questionID"],
                    "question": questions[i]["question"],
                    "topic": "general"
                }
                num_errors += 1

            with lock:
                results[i] = res
                progress_bar.update(1)
                progress_bar.set_postfix({
                    "num_errors": num_errors,
                })
    
    progress_bar.close()
    final_results = []
    for i, r in enumerate(results):
        if r is None:
            r = {
                "questionID": questions[i]["questionID"],
                "question": questions[i]["question"],
                "topic": "general"
            }
        final_results.append(r)
    return final_results

def classify_question_topic_new(questions: list[dict], config: ExperimentConfig):
    """Classify the topic of each question in parallel using multiple workers"""
    for i, p in enumerate(tqdm(questions, desc="Classifying topics")):
        if 'topic' in p:
            continue
        
        p['topic'] = p['subject'].lower()
        # assert p['topic'] in ['math', 'algebra', 'geography', 'history', 'chinese', 'general'], f"Unknown topic: {p['topic']}"
    return questions


def _classify_question_topic(system_prompt, classification_prompt, prompt: dict, idx: int, config: ExperimentConfig):
    """Enhanced version that classifies topic and routes to appropriate prompt"""


    def classify_topic_with_llm(system_prompt, classification_prompt, question: str) -> str:
        """Classify the question into one of three topics: math, geography, or history"""

        grammar = r'''
root ::= answer
answer ::= ("math" | "algebra" | "geography" | "history" | "chinese" | "other")
'''
        try:
            port = random.choice(config.Routers.TopicRouting.PORTS) #TODO: use dedicated port for topic routing
            if config.PORT_TO_MODEL[port].startswith('Qwen'):
                # disable thinking
                prompt_text = '/no_think ' + classification_prompt.format(question=question)
                data_json = {
                    'messages':[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt_text}
                    ],
                    "n_predict": 5,
                }
            else:
                prompt_text = classification_prompt.format(question=question)
                data_json = {
                    'messages':[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt_text}
                    ],
                    "n_predict": 5, "grammar": grammar
                }

            completion = requests.post(
                url=f"http://localhost:{port}/v1/chat/completions",
                headers={"Content-Type": "application/json"},
                json=data_json,
                timeout=30
            )
            topic = completion.json()['choices'][0]['message']['content'].strip()
            topic = topic.replace('<end_of_turn>', '').strip().lower()
            topic = topic.replace('<think>', '').replace('</think>', '').strip().lower()

            # Validate the response
            if topic in ['math', 'algebra', 'geography', 'history', 'chinese']:
                return topic
            else:
                return 'general'
        except Exception as e:
            print(f"Topic classification failed: {e}")
            return 'general'
    
    topic = classify_topic_with_llm(system_prompt, classification_prompt, prompt['question'])
    answer = {
        "questionID": prompt['questionID'],
        "question": prompt['question'],
        "topic": topic
    }
    return answer



def test_classify_question_topic(config: ExperimentConfig):
    test_questions = [
        {"questionID": 1, "question": "What is the capital of France?"},
        {"questionID": 2, "question": "Solve the equation x^2 - 4 = 0."},
        {"questionID": 3, "question": "Who was the first president of the United States?"},
        {"questionID": 4, "question": "What is the integral of x^2 dx?"},
        {"questionID": 5, "question": "Name the longest river in the world."},
        {"questionID": 6, "question": "When did World War II end?"},
        {"questionID": 7, "question": "Calculate the derivative of sin(x)."},
        {"questionID": 8, "question": "Which country has the largest population?"},
        {"questionID": 9, "question": "这是一个中文问题吗？"},
        {"questionID": 10, "question": "请解释一下量子力学的基本原理。"},
        {"questionID": 11, "question": "how do you say hi in Chinese?"},
        {"questionID": 12, "question": "中国的首都是哪里?"}
    ]

    for i, q in enumerate(test_questions):
        classified_results = _classify_question_topic(
            system_prompt=config.Routers.TopicRouting.SYSTEM_PROMPT,
            classification_prompt=config.Routers.TopicRouting.PROMPT,
            prompt=q,
            idx=i,
            config=config
        )
        print(f"Question ID: {classified_results['questionID']}, Topic: {classified_results['topic']}")
        breakpoint()