

import glob
import json
import os


if __name__ == "__main__":
    folder_path = 'cache/job-light-unlearning-a2be9f04-b8f67b61'
    pattern = os.path.join(folder_path, 'result__*.json')
    files = glob.glob(pattern)

    result = dict()

    for i in range(1, 6):
        result[f'{i}'] = {}

    for file in files:
        split = file.split('/')[-1]
        model_name = split.split('_')[2]

        with open(file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if model_name == 'baseline':
                errors = data['0']['errors']
                for i in range(1, 6):
                    result[f'{i}'][model_name] = errors
            else:
                for epoch in data:
                    result[epoch][model_name] = data[epoch]['results']['errors']
    
    json.dump(result, open('result.json', 'w', encoding='utf-8'), indent=4)
            