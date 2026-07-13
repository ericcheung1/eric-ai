import torch
from torch.utils.data import Dataset

class SlidingWindowDataset(Dataset):
    def __init__(self, token_ids, context_size=8, stride=1):
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.context_size = context_size
        self.stride = stride
    
    def __len__(self):
        if len(self.token_ids) <= self.context_size:
            return 0
        return (len(self.token_ids) - self.context_size - 1) // self.stride
        
    def __getitem__(self, idx):
        start_idx = idx * self.stride
        end_idx = start_idx + self.context_size

        x = self.token_ids[start_idx:end_idx]
        y = self.token_ids[start_idx+1:end_idx+1]

        return x, y
    