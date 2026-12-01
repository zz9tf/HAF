import os

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

TMA_MARKERS = ['cd163', 'cd3', 'cd56', 'cd68', 'cd8', 'he', 'mhc1', 'pdl1']
TABULAR = ['clinical', 'pathological', 'blood', 'icd', 'tma_cell_density']
CHANNELS = ['wsi=features'] + [f'tma={m}=features' for m in TMA_MARKERS] + [f'{t}=val' for t in TABULAR]
MODALITIES = ['wsi=features', 'tma=features'] + [f'{t}=val' for t in TABULAR]


def read(f, channel):
    node = f
    for key in channel.split('='):
        node = node[key]
    x = np.asarray(node[:])
    if x.ndim == 1:
        x = x.reshape(1, -1)
    elif x.ndim > 2:
        x = x.reshape(x.shape[0], -1)
    return x.astype(np.float32)


def has_channel(f, channel):
    node = f
    for key in channel.split('='):
        if key not in node:
            return False
        node = node[key]
    return True


class HancockDataset(Dataset):
    def __init__(self, csv_path, data_root, channels=CHANNELS):
        df = pd.read_csv(csv_path)
        self.channels = channels
        self.files = {r.case_id: os.path.join(data_root, r.h5_file_path) for r in df.itertuples()}
        self.labels = dict(zip(df.case_id, df.label))
        self.label_to_int = {l: i for i, l in enumerate(sorted(set(self.labels.values())))}
        self.case_ids = [c for c in sorted(self.files) if self.complete(self.files[c])]
        self.cache = {}

    def complete(self, path):
        if not os.path.exists(path):
            return False
        with h5py.File(path, 'r') as f:
            return all(has_channel(f, ch) for ch in self.channels)

    def __len__(self):
        return len(self.case_ids)

    def __getitem__(self, i):
        c = self.case_ids[i]
        if c not in self.cache:
            with h5py.File(self.files[c], 'r') as f:
                x = {ch: torch.from_numpy(read(f, ch)) for ch in self.channels}
            self.cache[c] = x, torch.tensor(self.label_to_int[self.labels[c]], dtype=torch.long)
        return self.cache[c]
