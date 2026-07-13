from research.tokenizer import tokenize
from research.tokenizer.tokenizer_v1 import read_vocab_json
from research.utils.dataset import SlidingWindowDataset
from torch.utils.data import DataLoader
import torch.nn as nn
import torch

from research.models.mlp_v1 import MyModel
corpus_path = "data/corpus_v1.txt"
vocab_path = "research/tokenizer/vocab_v1.json"

# initialize model

vocab_size = len(
    read_vocab_json(
        path=vocab_path
    )["vocab"]
)

model = MyModel(vocab_size=vocab_size)
cross_entropy = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    params=model.parameters(), 
    lr=0.002
)

# initialize dataset

inputs = tokenize(
    corpus_path=corpus_path,
    vocab_path=vocab_path
)
dataset = SlidingWindowDataset(token_ids=inputs)
dataloader = DataLoader(
    dataset=dataset,
    batch_size=32,
    shuffle=True
)

# training loop

model.train()

for batch_idx, (inputs, target) in enumerate(dataloader):
    
    total_batches = len(dataloader)
    batches_remaining = total_batches - 1 - batch_idx

    optimizer.zero_grad()

    outputs = model(inputs)
    loss = cross_entropy(outputs, target)
    print("loss:", loss, f"{total_batches-batches_remaining}/{total_batches}")

    loss.backward()

    optimizer.step()


torch.save(model.state_dict(), "research/weights/eric_ai_v1_2.pt")
