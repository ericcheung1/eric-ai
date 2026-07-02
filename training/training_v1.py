import torch
from torch import nn
import tokenizer as my_tokenizer
from tokenizer.tokenizer_v1 import read_vocab_json

torch.manual_seed(749031)
tokenized_corpus = my_tokenizer.tokenize(
    corpus_path="data/corpus_v1.txt",
    vocab_path="tokenizer/vocab_v1.json"
)
vocab = read_vocab_json(path="tokenizer/vocab_v1.json")["vocab"]
vocab_size = len(vocab)

from torch.utils.data import Dataset, DataLoader

class SlidingWindowDataset(Dataset):
    def __init__(self, token_ids, context_size=8, stride=1):
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.context_size = context_size
        self.stride = stride
    
    def __len__(self):
        if len(self.token_ids) <= self.context_size:
            return 0
        return (len(self.token_ids) - self.context_size) // self.stride
        
    def __getitem__(self, idx):
        start_idx = idx * self.stride
        end_idx = start_idx + self.context_size

        x = self.token_ids[start_idx:end_idx]
        y = self.token_ids[end_idx]

        return x, y
    
dataset = SlidingWindowDataset(token_ids=tokenized_corpus)
dataloader = DataLoader(dataset=dataset, batch_size=32, shuffle=True)

embedding_layer = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=32
)
linear_layer = nn.Linear(256, 64)
linear_layer2 = nn.Linear(64, 128)
output_layer = nn.Linear(128, vocab_size)
relu = nn.ReLU()
cross_entropy = nn.CrossEntropyLoss()
all_params = list(linear_layer.parameters()) + list(linear_layer2.parameters()) + list(output_layer.parameters())
optimizer = torch.optim.Adam(all_params, lr=0.001)

total_batches = len(dataloader)

for batch_idx, (input_tokens, target_token) in enumerate(dataloader):

    batches_remaining = total_batches - 1 - batch_idx
    samples_remaining = batches_remaining * dataloader.batch_size

    
    embedding = embedding_layer(input_tokens)
    flattened_embed = torch.flatten(embedding, start_dim=1)
    layer_1 = relu(linear_layer(flattened_embed))
    layer_2 = relu(linear_layer2(layer_1))

    logits = output_layer(layer_2)

    loss = cross_entropy(logits, target_token)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print("loss:", loss, f"{total_batches-batches_remaining}/{total_batches}")


torch.save({
    "embedding": embedding_layer.state_dict(),
    "linear1": linear_layer.state_dict(),
    "linear2": linear_layer2.state_dict(),
    "output": output_layer.state_dict()
}, "eric_ai_v1.pt")
