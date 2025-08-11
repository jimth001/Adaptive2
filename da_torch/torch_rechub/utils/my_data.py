import random
import torch
import numpy as np
import pandas as pd
import tqdm
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, mean_squared_error
from torch.utils.data import Dataset, DataLoader, random_split

class TensorDataset(Dataset):
    def __init__(self, data_path):
        print(f'loading data from {data_path}')
        self.data = torch.load(data_path)
        if isinstance(self.data, pd.DataFrame):
            self.data = self.data.values.astype(np.float32)
        # self.x = self.data.iloc[:,1:]
        # self.y = self.data.iloc[:,0]
        self.x = self.data[:,1:]
        self.y = self.data[:,0]

        self.x = torch.tensor(self.x, dtype=torch.float32)
        self.y = torch.tensor(self.y, dtype=torch.float32)



    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

class DataGenerator(object):

    def __init__(self, data_path):
        super().__init__()
        self.dataset = TensorDataset(data_path)
        self.length = len(self.dataset)
    def generate_dataloader(self, split_ratio=[0.7, 0.1], 
                            batch_size=256, num_workers=16):
        train_size = int(self.length * split_ratio[0])
        val_size = int(self.length * split_ratio[1])
        test_size = self.length - train_size - val_size
        print(f'the samples of train, val, test are {train_size}, {val_size}, {test_size}')
        train_dataset, val_dataset, test_dataset = random_split(self.dataset, [train_size, val_size, test_size])
        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        return train_dataloader, val_dataloader, test_dataloader


