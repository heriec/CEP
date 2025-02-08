import pandas as pd

from ar.datasets import TryLoad


def printCache():
    df = pd.read_feather("./cache/job-light-a2be9f04/cast_info-ALL.df")
    print(df)
    df = pd.read_feather(
        "./cache/job-light-unlearning-a2be9f04-7abb8a84/remain/cast_info-ALL.df")
    print(df)
    df = pd.read_feather(
        "./cache/job-light-unlearning-a2be9f04-7abb8a84/deleted/cast_info-ALL.df")
    print(df)
    df = pd.read_feather("./cache/job-light-a2be9f04/cast_info.bct")
    print(df)
    df = pd.read_feather(
        "./cache/job-light-unlearning-a2be9f04-7abb8a84/cast_info.jct")
    print(df)
    df = pd.read_feather("./cache/job-light-a2be9f04/cast_info.jct")
    print(df)
    df = pd.read_feather(
        "./cache/job-light-unlearning-a2be9f04-7abb8a84/cast_info.jct")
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
