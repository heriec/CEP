import json
import os

import pandas as pd


def loss_to_file(loss, filename):
    """lossjson"""
    if os.path.exists(filename):
        with open(filename, 'r') as f:
            data = json.load(f)
    else:
        data = []
    data.append(loss)
    with open(filename, 'w') as f:
        json.dump(data, f)

def loss_to_csv(loss, filename):
    """losscsv"""
    if os.path.exists(filename):
        pd.read_csv(filename, header=None).append(loss).to_csv(filename, header=None, index=None)
    else:
        pd.DataFrame(loss).to_csv(filename, header=None, index=None)