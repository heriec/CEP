import pandas as pd

from ar.datasets import TryLoad


def printCache():
    df = pd.read_feather("./cache/job-light-a2be9f04/title-ALL.df")
    print(df)
    df = pd.read_feather(
        "./cache/job-light-unlearning-a2be9f04-242c2616/remain/title-ALL.df")
    print(df)
    df = pd.read_feather(
        "./cache/job-light-unlearning-a2be9f04-242c2616/deleted/title-ALL.df")
    print(df)
    df = pd.read_feather("./cache/job-light-a2be9f04/title.bct")
    print(df)
    df = pd.read_feather(
        "./cache/job-light-unlearning-a2be9f04-242c2616/remain/title.jct")
    print(df)
    df = pd.read_feather("./cache/job-light-a2be9f04/title.jct")
    print(df)
    df = pd.read_feather(
        "./cache/job-light-unlearning-a2be9f04-242c2616/remain/title.jct")
    print(df)


def read_csv():
    df = TryLoad("title", "./datasets/job/title.csv",
                 use_cols=None, type_casts={}, escapechar='\\').data
    # 看每列数据set的个数
    column_counts = df.nunique()
    print(column_counts)
    unique_values_set = set(df['production_year'].dropna())
    print(unique_values_set)


if __name__ == "__main__":
    printCache()
