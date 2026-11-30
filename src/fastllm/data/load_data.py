"""Question-set loaders.

``load_questions_from_file`` is what the benchmark uses. The ``load_questions(name)``
builders reproduce how the team assembled the dev sets from public datasets
(several download from the Hugging Face Hub and need ``fastllm[datasets]``).
Relative paths resolve against ``fastllm.paths.data_dir()``.
"""
import csv
import json
import random
import re
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from fastllm.paths import data_dir


class _LazyDatasets:
    """Import Hugging Face `datasets` only when a Hub-backed set is requested."""

    def __getattr__(self, name):
        import datasets as _datasets

        return getattr(_datasets, name)


datasets = _LazyDatasets()


def _data(path: str) -> Path:
    """Resolve a path from the old `data/...` layout against data_dir()."""
    p = Path(path)
    if p.is_absolute():
        return p
    parts = p.parts[1:] if p.parts and p.parts[0] == "data" else p.parts
    return data_dir().joinpath(*parts)

subjects_list = ['algebra', 'history', 'geography', 'chinese']

def load_questions(name:str, num_samples: int = None):
    # Dummy implementation for loading questions
    # Current index to make sure the question IDs are unique when loading all questions

    if name == 'dummy':
        questions = [
            {'org_questionID': 1, 'question': 'What is the capital of France?'},
            {'org_questionID': 2, 'question': 'Who wrote "1984"?'}
        ]
    elif name == 'sample':
        file = pd.read_excel(_data("data/sample/sample_questions.xlsx"))
        file['dataset_name'] = 'sample'
        file = file.rename(columns={'questionID': 'org_questionID'})
        file = file[['dataset_name', 'org_questionID', 'question', 'answer']]
        file = file.to_json(orient='records')
        questions = json.loads(file)

    elif name == 'llm-science':
        file = pd.read_csv(_data("data/llm-science/train.csv"))

        file['question'] = (
            file['prompt']
            .str.cat(file['A'], sep='\nA. ')
            .str.cat(file['B'], sep='\nB. ')
            .str.cat(file['C'], sep='\nC. ')
            .str.cat(file['D'], sep='\nD. ')
            .str.cat(file['E'], sep='\nE. ')
        )
        file['dataset_name'] = 'llm-science'
        file = file.rename(columns={'ground_truth':'answer'})
        file = file.rename(columns={'questionID': 'org_questionID'})
        file = file[['dataset_name', 'org_questionID', 'question', 'answer']]
        questions = json.loads(file.to_json(orient='records'))
        for item in questions:
            item['n_answer_tokens'] = len(item['answer'].split())
            item['n_question_tokens'] = len(item['question'].split())
            item['subject'] = 'science'
            item['question_type'] = 'multiple-choice'

    elif name == 'tiny_qa_benchmark':
        dataset = datasets.load_dataset("vincentkoc/tiny_qa_benchmark", split="train")
        data = dataset.to_dict()

        questions = []
        for i in range(len(data['text'])):
            questions.append({
                'dataset_name': 'tiny_qa_benchmark',
                'subject': 'general',
                'org_questionID': i,
                'question': data['text'][i],
                'answer': data['metadata'][i]['context'],
                'n_answer_tokens': len(data['metadata'][i]['context'].split()),
                'n_question_tokens': len(data['text'][i].split()),
                'question_type': 'factual'
            })

    elif name == 'georag_qa':
        data=datasets.load_dataset('GeoGPT-Research-Project/GeoRAG-QA')['data']

        questions = []
        for i, item in enumerate(data):
            questions.append({
                'dataset_name': 'georag_qa',
                'subject': 'geography',
                'org_questionID': item['idx'],
                'question': item['question'],
                'answer': item['original_ground_truth'],
                'n_answer_tokens': len(item['original_ground_truth'].split()),
                'n_question_tokens': len(item['question'].split()),
                'question_type': 'factual'
            })

    elif name == 'pop-qa':
        data=datasets.load_dataset('akariasai/PopQA')['test']

        questions = []
        for i, item in enumerate(data):
            questions.append({
                'dataset_name': 'pop-qa',
                'subject': 'general',
                'org_questionID': item['id'],
                'question': item['question'],
                'answer': item['possible_answers'],
                'n_answer_tokens': len(item['possible_answers'].split()),
                'n_question_tokens': len(item['question'].split()),
                'question_type': 'factual'
            })

    elif name == 'sat_history':
        file=pd.read_csv(_data('data/sat_history/sat_world_and_us_history.csv'))
        file['question'] = (
            file['prompt']
            .str.cat(file['A'], sep='\nA. ')
            .str.cat(file['B'], sep='\nB. ')
            .str.cat(file['C'], sep='\nC. ')
            .str.cat(file['D'], sep='\nD. ')
            .str.cat(file['E'], sep='\nE. ')
        )
        file['dataset_name'] = 'sat_history'

        file = json.loads(file.to_json(orient='records'))

        questions = []
        for i, item in enumerate(file):
            if item['question'] is None: continue
            questions.append({
                'dataset_name': 'sat_history',
                'subject': 'history',
                'org_questionID': item['id'],
                'question': item['question'],
                'answer': item['answer'],
                'n_answer_tokens': len(item['answer'].split()),
                'n_question_tokens': len(item['question'].split()),
                'question_type': 'multiple-choice'
            })
    elif name == 'benchmark':
        questions = []
        for subset in ['sample', 'simpleqa', 'tiny_qa_benchmark', 'sat_history', 'mmlu', 'world_history_1500', 'geography100000']:
            questions.extend(load_questions(subset,
                                            num_samples=num_samples))

    elif name == 'all':
        questions = []
        for subset in tqdm(['simpleqa', 'sample', 'squad', 'llm-science', 'georag_qa', 'pop-qa', 'general-knowledge','tiny_qa_benchmark',
                            'sat_history', 'mmlu', 'world_history_1500', 'geography100000',
                            # 'chinese_sample',
                            'chinese_CMRC']):
            questions.extend(load_questions(subset,
                                            num_samples=num_samples))

    elif name == 'squad':
        dataset = datasets.load_dataset("squad", split="validation")
        data = dataset.to_dict()

        # dataset has context

        questions = []
        for i in range(len(data['question'])):
            questions.append({
                'dataset_name': 'squad',
                'subject': 'general',
                'org_questionID': data['id'][i],
                'question': data['question'][i],
                'answer': " or ".join([f"'{text}'" for text in list(set(data['answers'][i]['text']))]),
                'n_answer_tokens': len(list(set(data['answers'][i]['text']))[0].split()),
                'n_question_tokens': len(data['question'][i].split()),
                'question_type': 'factual'
            })

    elif name == 'general-knowledge':
        dataset = datasets.load_dataset("MuskumPillerum/General-Knowledge", 'default')
        data = dataset['train'].to_dict()

        questions = []
        for i in range(len(data['Question'])):
            if data['Question'][i] is None or data['Answer'][i] is None:
                continue
            if data['Question'][i] is None or data['Answer'][i] is None:
                continue
            questions.append({
                'dataset_name': 'general-knowledge',
                'subject': 'general',
                'org_questionID': i,
                'question': data['Question'][i],
                'answer': data['Answer'][i],
                'n_answer_tokens': len(data['Answer'][i].split()),
                'n_question_tokens': len(data['Question'][i].split()),
                'question_type': 'factual'
            })

    elif name == 'mmlu':
        all_datasets = datasets.load_dataset("cais/mmlu", "all")

        questions = []
        for split in ['test', 'validation', 'dev', 'auxiliary_train']:
            dataset = all_datasets[split]
            data = dataset.to_dict()

            for i in range(len(data['question'])):
                subject = data['subject'][i]
                if subject not in ['abstract_algebra', 'elementary_mathematics', 'high_school_european_history', 'high_school_geography','high_school_mathematics','prehistory']:
                    continue

                choices = data['choices'][i]
                # add a,b,c,d to choces
                choices = [f"{chr(97 + j).upper()}. {choice}" for j, choice in enumerate(choices)]
                answer_idx = data['answer'][i]
                answer_text = choices[answer_idx]
                question = data['question'][i] + "\nChoose from list below: \n\t" + "\n\t".join(choices)
                questions.append({
                    'dataset_name': 'mmlu',
                    'subject': 'algebra' if subject in ['abstract_algebra', 'elementary_mathematics','high_school_mathematics'] else 'history' if subject in ['high_school_european_history','prehistory'] else 'geography',
                    'org_questionID': i,
                    'question': question,
                    'answer': answer_text,
                    'n_answer_tokens': len(answer_text.split()),
                    'n_question_tokens': len(data['question'][i].split()),
                    'question_type': 'multiple-choice'
                })

    elif name == 'world_history_1500':
        all_datasets = datasets.load_dataset("nielsprovos/world-history-1500-qa")
        data = all_datasets['train']['qa_pairs'][0]

        questions = []
        for i in range(len(data)):
            questions.append({
                'dataset_name': 'world_history_1500',
                'subject': 'history',
                'org_questionID': i,
                'question': data[i]['question'],
                'answer': '.'.join(data[i]['answer'].split('.')[:2]), # only take first two sentences as answer
                'n_answer_tokens': len('.'.join(data[i]['answer'].split('.')[:2]).split()),
                'n_question_tokens': len(data[i]['question'].split()),
                'question_type': 'factual'
            })

    elif name == 'geography100000':
        data = pd.read_csv(_data('data/geography/geographydata_100000_expanded.csv'))
        data = data.drop_duplicates()
        questions = []
        for i, row in data.iterrows():
            questions.append({
                'dataset_name': 'geography100000',
                'subject': 'geography',
                'org_questionID': i,
                'question': row['Question'],
                'answer': row['Answer'],
                'n_answer_tokens': len(row['Answer'].split()),
                'n_question_tokens': len(row['Question'].split()),
                'question_type': 'factual'
            })

    elif name == 'simpleqa':
        data = pd.read_csv(_data("data/simpleqa/simpleqa_verified.csv"))
        questions = []
        for i, row in data.iterrows():
            if row['topic'] in ['History', 'Geography', 'Science and technology']:
                subject = 'history' if row['topic']=='History' else 'geography' if row['topic']=='Geography' else 'science'
                questions.append({
                    'dataset_name': 'simpleqa',
                    'subject': subject,
                    'org_questionID': row['original_index'],
                    'question': row['problem'],
                    'answer': row['answer'],
                    'n_answer_tokens': len(row['answer'].split()),
                    'n_question_tokens': len(row['problem'].split()),
                    'question_type': 'factual'
                })

    elif name == 'algebra':
        all_datasets = datasets.load_dataset("datafreak/Math-algebra")
        data = all_datasets['train']
        questions = []
        for i in range(len(data)):
            if len(data[i]['solution'].split()) > 256:
                continue
            questions.append({
                'dataset_name': 'algebra',
                'subject': 'algebra',
                'org_questionID': i,
                'question': data[i]['problem'],
                'answer': data[i]['solution'],
                'n_answer_tokens': len(data[i]['solution'].split()),
                'n_question_tokens': len(data[i]['problem'].split()),
                'question_type': 'reasoning'
            })

    elif name == 'chinese_sample':
        data = pd.read_csv(_data('data/final/pre_final_benchmark/sampled_chinese_data.csv'))
        questions = []
        for i, row in data.iterrows():

            questions.append({
                'dataset_name': row['dataset_name'],
                'subject': 'chinese',
                'org_questionID': row['questionID'],
                'question': row['question'],
                'answer': row['ground_truth'],
                'n_answer_tokens': row['n_answer_tokens'],
                'n_question_tokens': row['n_question_tokens']
            })
    elif name == 'chinese_CMRC':
        data = datasets.load_dataset("cmrc2018")
        questions = []

        for subset in ['train', 'test', 'validation']:
            subset_data = data[subset].to_dict()
            subset_df = pd.DataFrame.from_dict(subset_data)
            culture_subset_df = subset_df[subset_df['context'].str.contains('文化')]

            for i, row in culture_subset_df.iterrows():
                questions.append({
                    'dataset_name': 'chinese_CMRC',
                    'subject': 'chinese',
                    'org_questionID': row['id'],
                    'question': row['question'],
                    'answer': row['answers']['text'][0],
                    # 'n_answer_tokens': None,
                    # 'n_question_tokens': None,
                    'n_answer_tokens': count_tokens_chinese(row['answers']['text'][0]),
                    'n_question_tokens': count_tokens_chinese(row['question'])
                })


    else:
        raise ValueError(f"Unknown question set name: {name}")


    if num_samples is not None:
        if num_samples < len(questions):
            return random.choices(questions, k=num_samples)

    return questions


def load_history_questions(num_samples: int = None):
    data1 = load_questions('world_history_1500')
    data2 = load_questions('sat_history')

    data_ = pd.read_csv(_data("data/simpleqa/simpleqa_verified.csv"))
    data3 = []
    for i, row in data_.iterrows():
        if row['subject'] in ['History']:
            data3.append({
                'dataset_name': 'simpleqa',
                'subject': 'history',
                'org_questionID': row['original_index'],
                # 'org_questionID': curr_index + i,
                'question': row['problem'],
                'answer': row['answer'],
                'n_answer_tokens': len(row['answer'].split()),
                'n_question_tokens': len(row['problem'].split()),
                'question_type': 'factual'
            })

    data_ = datasets.load_dataset("cais/mmlu", "all")
    data4 = []
    for split in ['test', 'validation', 'dev', 'auxiliary_train']:
        dataset = data_[split]
        data = dataset.to_dict()

        for i in range(len(data['question'])):
            subject = data['subject'][i]
            if subject not in ['high_school_european_history', 'prehistory']:
                continue

            choices = data['choices'][i]
            # add a,b,c,d to choces
            choices = [f"{chr(97 + j).upper()}. {choice}" for j, choice in enumerate(choices)]
            answer_idx = data['answer'][i]
            answer_text = choices[answer_idx]
            question = data['question'][i] + "\nChoose from list below: \n\t" + "\n\t".join(choices)
            data4.append({
                'dataset_name': 'mmlu',
                'subject': 'history',
                'org_questionID': i,
                'question': question,
                'answer': answer_text,
                'n_answer_tokens': len(answer_text.split()),
                'n_question_tokens': len(data['question'][i].split()),
                'question_type': 'multiple-choice'
            })

    if num_samples is not None:
        questions = np.random.choice(data1, num_samples).tolist() + np.random.choice(data2, num_samples).tolist() + np.random.choice(data3, num_samples).tolist() + np.random.choice(data4, num_samples).tolist()
        random.shuffle(questions)
    else:
        questions = data1 + data2 + data3 + data4

    return questions

def load_geography_questions(num_samples: int = None):
    data = load_questions('geography100000')

    data_ = pd.read_csv(_data("data/simpleqa/simpleqa_verified.csv"))
    data1 = []
    for i, row in data_.iterrows():
        if row['subject'] in ['Geography']:
            data1.append({
                'dataset_name': 'simpleqa',
                'subject': 'geography',
                'org_questionID': row['original_index'],
                'question': row['problem'],
                'answer': row['answer'],
                'n_answer_tokens': len(row['answer'].split()),
                'n_question_tokens': len(row['problem'].split()),
                'question_type': 'factual'
            })

    data_ = datasets.load_dataset("cais/mmlu", "all")
    data2 = []
    for split in ['test', 'validation', 'dev', 'auxiliary_train']:
        dataset = data_[split]
        data_dict = dataset.to_dict()

        for i in range(len(data_dict['question'])):
            subject = data_dict['subject'][i]
            if subject not in ['high_school_geography']:
                continue

            choices = data_dict['choices'][i]
            # add a,b,c,d to choces
            choices = [f"{chr(97 + j).upper()}. {choice}" for j, choice in enumerate(choices)]
            answer_idx = data_dict['answer'][i]
            answer_text = choices[answer_idx]
            question = data_dict['question'][i] + "\nChoose from list below: \n\t" + "\n\t".join(choices)
            data2.append({
                'dataset_name': 'mmlu',
                'subject': 'geography',
                'org_questionID': i,
                'question': question,
                'answer': answer_text,
                'n_answer_tokens': len(answer_text.split()),
                'n_question_tokens': len(data_dict['question'][i].split()),
                'question_type': 'multiple-choice'
            })

    if num_samples is not None:
        questions = np.random.choice(data, num_samples).tolist() + np.random.choice(data1, num_samples).tolist() + np.random.choice(data2, num_samples).tolist()
        random.shuffle(questions)
    else:
        questions = data + data1 + data2

    return questions

def load_math_questions(num_samples=None):
    data1 = load_questions('algebra')
    data2 = datasets.load_dataset("cais/mmlu", "all")

    questions = []
    for split in ['test', 'validation', 'dev', 'auxiliary_train']:
        dataset = data2[split]
        data = dataset.to_dict()

        for i in range(len(data['question'])):
            subject = data['subject'][i]
            if subject not in ['elementary_mathematics','high_school_mathematics']:
                continue

            choices = data['choices'][i]
            # add a,b,c,d to choces
            choices = [f"{chr(97 + j).upper()}. {choice}" for j, choice in enumerate(choices)]
            answer_idx = data['answer'][i]
            answer_text = choices[answer_idx]
            question = data['question'][i] + "\nChoose from list below: \n\t" + "\n\t".join(choices)
            questions.append({
                'dataset_name': 'mmlu',
                'subject': 'algebra',
                'org_questionID': i,
                'question': question,
                'answer': answer_text,
                'n_answer_tokens': len(answer_text.split()),
                'n_question_tokens': len(data['question'][i].split()),
                'question_type': 'multiple-choice'
            })

    if num_samples is not None:
        all_questions = np.random.choice(data1, num_samples).tolist() + np.random.choice(questions, num_samples).tolist()
        random.shuffle(all_questions)
    else:
        all_questions = data1 + questions

    return all_questions

def load_science_questions(num_samples: int = None):
    data = load_questions('llm-science')

    data_ = pd.read_csv(_data("data/simpleqa/simpleqa_verified.csv"))
    data2 = []
    for i, row in data_.iterrows():
        if row['topic'] in ['Science and technology']:
            topic = 'science'
            data2.append({
                'dataset_name': 'simpleqa',
                'subject': topic,
                'questionID': row['original_index'],
                'question': row['problem'],
                'answer': row['answer'],
                'n_answer_tokens': len(row['answer'].split()),
                'n_question_tokens': len(row['problem'].split()),
                'question_type': 'factual'
            })

    if num_samples is not None:
        data = np.random.choice(data, num_samples).tolist() + np.random.choice(data2, num_samples).tolist()
    else:
        data = data + data2

    return data


def load_chinese_questions(num_samples: int = None):
    ds1 = datasets.load_dataset("YeungNLP/firefly-train-1.1M")
    ds2 = datasets.load_dataset("OpenStellarTeam/Chinese-SimpleQA")

    questions = []
    for item in ds1['train']:
        questions.append({
            'dataset_name': 'firefly-train-1.1M',
            'subject': 'chinese',
            'questionID': item['id'],
            'question': item['question'],
            'answer': item['answer'],
            'n_answer_tokens': len(item['answer'].split()),
            'n_question_tokens': len(item['question'].split()),
            'question_type': 'factual'
        })
    for item in ds2['train']:
        questions.append({
            'dataset_name': 'Chinese-SimpleQA',
            'subject': 'chinese',
            'questionID': item['id'],
            'question': item['question'],
            'answer': item['answer'],
            'n_answer_tokens': len(item['answer'].split()),
            'n_question_tokens': len(item['question'].split()),
            'question_type': 'factual'
        })

    return questions

def load_questions_from_file(file_paths: List[str], limit: Optional[int] = None) -> List[dict]:
    """Load and concatenate CSV/XLSX question files.

    Exact duplicate rows are dropped and ``questionID`` is renumbered 0..N-1 so IDs
    are unique across files (some dev sets, e.g. questions_1611.csv, contain
    duplicate IDs). The file's own ID is kept in ``source_questionID``, and the
    file name in ``source_file``.
    """
    frames = []
    for file_path in file_paths:
        path = _data(file_path)
        df = pd.read_excel(path) if path.suffix in (".xlsx", ".xls") else pd.read_csv(path)
        df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]
        if "questionID" in df.columns:
            df = df.rename(columns={"questionID": "source_questionID"})
        df["source_file"] = path.name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "source_file"])
    if limit is not None:
        df = df.head(limit)
    df = df.reset_index(drop=True)
    df["questionID"] = range(len(df))
    df = df.astype(object).where(pd.notna(df), None)
    return df.to_dict(orient="records")


def load_benchmark_questions(version: str = '0311', **kwargs):
    df = pd.read_csv(_data(f'final/questions_{version}.csv'))
    # reid questionIDs
    # df = pd.read_csv("/app/src/data/final/pre_final_benchmark/sampled_math_data.csv")
    df['questionID'] = range(len(df))
    questions = df.to_dict(orient='records')
    return questions

def load_random_questions(version: str = None, num_samples: int = None, random_state: int=42, add_noise: bool = False, save: bool = False):

    all_questions = pd.read_csv(_data('data/all_questions.csv'))
    selected_questions_df = pd.DataFrame()

    for subject in subjects_list:
        subject_df = all_questions[all_questions['subject']==subject]
        subject_selected_df = subject_df.sample(n=int(num_samples/len(subjects_list)), random_state=random_state)
        selected_questions_df = pd.concat([selected_questions_df, subject_selected_df])

    # Add noise samples from science subject
    if add_noise:
        subject_df = all_questions[all_questions['subject']=='science']
        subject_selected_df = subject_df.sample(n=10, random_state=random_state)
        selected_questions_df = pd.concat([selected_questions_df, subject_selected_df])

    selected_questions_df = selected_questions_df.reset_index(drop=True)
    if save:
        selected_questions_df.to_csv(_data(f'final/samples/questions_{num_samples}s_{version}_{random_state}.csv'))

    questions = selected_questions_df.to_dict(orient='records')
    return questions

def load_latency_benchmark_questions(*args, **kwargs):
    questions = pd.read_csv(_data("data/sample/sample_data.csv"))
    questions['questionID'] = range(len(questions))
    questions = questions.to_dict(orient='records')
    return questions

def count_tokens_chinese(input_text):
    """Estimate tokens for Chinese text (GPT-style)"""
    if not input_text or pd.isna(input_text):
        return 0
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', input_text))
    english_words = len(re.findall(r'[a-zA-Z]+', input_text))
    numbers = len(re.findall(r'\d+', input_text))
    # punctuation = len(re.findall(r'[^\w\s\u4e00-\u9fff]', text))
    tokens = int(chinese_chars + english_words + numbers)
    return tokens

def save_list_to_csv(input_list: list, filename: str):

    headers = input_list[0].keys()

    with open(filename, 'w', newline='') as output_file:
        dict_writer = csv.DictWriter(output_file, headers)
        dict_writer.writeheader()
        dict_writer.writerows(input_list)
