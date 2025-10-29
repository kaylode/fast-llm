import pandas as pd
import json

import datasets

def load_questions(name:str):
    # Dummy implementation for loading questions

    if name == 'dummy':
        return [
            {'questionID': 1, 'question': 'What is the capital of France?'},
            {'questionID': 2, 'question': 'Who wrote "1984"?'}
        ]
    elif name == 'sample':
        file = pd.read_excel("../data/sample/sample_questions.xlsx").to_json(orient='records')
        file = json.loads(file)
        
        return file

    elif name == 'llm-science':
        file = pd.read_csv("../data/llm-science/train.csv")

        file['question'] = (
            file['prompt']
            .str.cat(file['A'], sep='\nA. ')
            .str.cat(file['B'], sep='\nB. ')
            .str.cat(file['C'], sep='\nC. ')
            .str.cat(file['D'], sep='\nD. ')
        )
        file = json.loads(file.to_json(orient='records'))[:5]

        return file
    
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
        
        return questions
    elif name == 'georag_qa':
        data=datasets.load_dataset('GeoGPT-Research-Project/GeoRAG-QA')['data']

        questions = []
        for item in data:
            questions.append({
                'questionID': item['idx'],
                'question': item['question'],
                'ground_truth': item['original_ground_truth']
            })

        return questions
    else:
        raise ValueError(f"Unknown question set name: {name}")
