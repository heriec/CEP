

import glob
import hashlib
import json
import os

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from utils.config import load_filter_config


def find_folder_path(filters):
    filter = load_filter_config(filters)
    filter_hash = hashlib.sha1(str(filter).encode()).hexdigest()[:8]
    # 找到对应的文件夹后缀为filter_hash的文件夹
    folder_path = glob.glob(f'cache/*{filter_hash}')
    if len(folder_path) == 0:
        raise Exception('No such folder')
    return folder_path[0]


def export_json(folder_path):
    pattern = os.path.join(folder_path, 'result__*_20.json')
    files = glob.glob(pattern)

    result = dict()

    for i in range(1, 21):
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

    # json.dump(result, open('result.json', 'w', encoding='utf-8'), indent=4)
    return result


def draw_box_plot(data):
    values = []
    groups = []
    epochs = []

    for epoch, models in data.items():
        for model_name, errors in models.items():
            values.extend(errors)
            groups.extend([model_name] * len(errors))  # 提取'model'作为类别名
            epochs.extend([f'epoch {epoch}'] * len(errors))

    # 创建 DataFrame
    df = pd.DataFrame({'epoch': epochs, 'q-rror': values, 'model': groups})

    # 绘制分组箱线图
    plt.figure(figsize=(16, 6), constrained_layout=True)
    order = ['baseline', 'retrain', 'fine-tune', 'negatgrad', 'projected-gradient', 'prune-synflow']
    sns.boxplot(x='epoch', y='q-rror', hue='model', data=df, hue_order=None)

    plt.ylim(0.5, 14)
    plt.title('Boxplot of Model Errors by Epoch')
    plt.xlabel('epoch')
    plt.ylabel('q-error')
    plt.legend(bbox_to_anchor=(1, 1), loc='upper left', title='Model')
    plt.axhline(y=2.45, color='r', linestyle='--')
    # plt.show()
    plt.savefig('box_plot.png')


if __name__ == "__main__":
    filters = 'imdb-title-range_full-production_year-1999~2010_1'
    folder_path = find_folder_path(filters)
    print(folder_path)
    json = export_json(folder_path)
    draw_box_plot(json)
    print('ok')
