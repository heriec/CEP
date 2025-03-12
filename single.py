import json
import os

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

if __name__ == "__main__":
    data = json.loads(open('./cache/job-light-unlearning-a2be9f04-242c2616/result__prune-synflow_70.json', 'r', encoding='utf-8').read())
    data = [d['results']['errors'] for d in data.values()]
    df = pd.DataFrame(data).transpose()

    # 绘制箱线图
    plt.figure(figsize=(20, 6))
    plt.ylim(0.5, 10)
    df.boxplot(column=[i for i in range(0, len(data))])
    plt.title('retrain_20')
    plt.ylabel('q-error')
    # plt.show()
    plt.savefig('single.png')

