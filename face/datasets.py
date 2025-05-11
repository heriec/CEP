import os
import numpy as np
from torch.utils.data import Dataset


class BJAQDataset(Dataset):
    def __init__(self, data_PATH, dataset_name, split='train', frac=None):
        path = os.path.join(data_PATH, '{}.npy'.format(dataset_name))

        self.data = np.load(path).astype(np.float32)

        self.n, self.dim = self.data.shape

        rng = np.random.RandomState(1234)
        noise = rng.rand(self.data.shape[0], self.data.shape[1])

        noise[:, -1] *= 0.1
        self.data += noise
        mu = self.data.mean(axis=0)
        s = self.data.std(axis=0)
        print("mu:")
        print(list(mu))
        print("s:")
        print(list(s))

        for i in range(self.dim):
            self.data[:, i] = (self.data[:, i] - mu[i])/s[i]

    def __getitem__(self, item):
        return self.data[item]

    def __len__(self):
        return self.n
