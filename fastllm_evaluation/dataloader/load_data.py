import pandas as pd
import json
import random
import datasets

def load_questions(name:str, num_samples: int = None):
    # Dummy implementation for loading questions

    if name == 'dummy':
        questions = [
            {'questionID': 1, 'question': 'What is the capital of France?'},
            {'questionID': 2, 'question': 'Who wrote "1984"?'}
        ]
    elif name == 'sample':
        file = pd.read_excel("data/sample/sample_questions.xlsx").to_json(orient='records')
        questions = json.loads(file)
        
    elif name == 'llm-science':
        file = pd.read_csv("data/llm-science/train.csv")

        file['question'] = (
            file['prompt']
            .str.cat(file['A'], sep='\nA. ')
            .str.cat(file['B'], sep='\nB. ')
            .str.cat(file['C'], sep='\nC. ')
            .str.cat(file['D'], sep='\nD. ')
        )
        questions = json.loads(file.to_json(orient='records'))
    
    elif name == 'tiny_qa_benchmark':
        dataset = datasets.load_dataset("vincentkoc/tiny_qa_benchmark", split="train")
        data = dataset.to_dict()

        questions = []
        for i in range(len(data['text'])):
            questions.append({
                'questionID': i,
                'question': data['text'][i],
                'ground_truth': data['metadata'][i]['context']
            })
        
    elif name == 'georag_qa':
        data=datasets.load_dataset('GeoGPT-Research-Project/GeoRAG-QA')['data']

        questions = []
        for item in data:
            questions.append({
                'questionID': item['idx'],
                'question': item['question'],
                'ground_truth': item['original_ground_truth']
            })

    elif name == 'pop-qa':
        data=datasets.load_dataset('akariasai/PopQA')['test']

        questions = []
        for item in data:
            questions.append({
                'questionID': item['id'],
                'question': item['question'],
                'ground_truth': item['possible_answers']
            })

    elif name == 'sat_history':
        file=pd.read_csv('data/sat_history/sat_world_and_us_history.csv')
        file['question'] = (
            file['prompt']
            .str.cat(file['A'], sep='\nA. ')
            .str.cat(file['B'], sep='\nB. ')
            .str.cat(file['C'], sep='\nC. ')
            .str.cat(file['D'], sep='\nD. ')
        )
        
        file = json.loads(file.to_json(orient='records'))

        questions = []
        for item in file:
            questions.append({
                'questionID': item['id'],
                'question': item['question'],
                'ground_truth': item['answer']
            })
    elif name == 'all':
        questions = []
        for subset in ['dummy', 'sample', 'llm-science', 'tiny_qa_benchmark', 'georag_qa', 'pop-qa', 'sat_history']:
            questions.extend(load_questions(subset, num_samples=num_samples))
    else:
        raise ValueError(f"Unknown question set name: {name}")
    

    if num_samples is not None:
        if num_samples < len(questions):
            return random.choices(questions, k=num_samples)

    return questions


if __name__ == "__main__":

    questions = load_questions('all')
    print(questions)