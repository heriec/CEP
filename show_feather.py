
import os
import pickle
import pandas as pd

df = pd.read_feather("./cache/job-light-a2be9f04/cast_info-ALL.df")
print(df)
df = pd.read_feather("./cache/job-light-unlearning-a2be9f04-1d889284/cast_info-ALL.df")
print(df)
df = pd.read_feather("./cache/job-light-a2be9f04/cast_info.bct")
print(df)
df = pd.read_feather("./cache/job-light-unlearning-a2be9f04-1d889284/cast_info.jct")
print(df)
df = pd.read_feather("./cache/job-light-a2be9f04/cast_info.jct")
print(df)
df = pd.read_feather("./cache/job-light-unlearning-a2be9f04-1d889284/cast_info.jct")
print(df)