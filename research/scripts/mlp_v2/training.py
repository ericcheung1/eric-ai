from research.tokenizer import tokenize
from research.tokenizer.tokenizer_v1 import read_vocab_json
from research.utils.dataset import SlidingWindowDataset
from torch.utils.data import DataLoader
import torch.nn as nn
import torch

from research.models.mlp_v2 import DeepNarrow
from research.models.mlp_v1 import MyModel
corpus_path = "data/corpus_v1.txt"
vocab_path = "research/tokenizer/vocab_v1.json"

# initialize model

vocab_size = len(
    read_vocab_json(
        path=vocab_path
    )["vocab"]
)

model = DeepNarrow(vocab_size=vocab_size)
cross_entropy = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    params=model.parameters(), 
    lr=0.001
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

    # Flatten out the batch and sequence dimensions together
    # New shapes: outputs -> (batch_size * sequence_length, vocab_size)
    #             target  -> (batch_size * sequence_length)

    # outpus_flat becomes batch * sequence_length of raw logits
    # target_flat becomes batch * sequence_length of raw token IDs

    outputs_flat = outputs.view(-1, outputs.size(-1))
    target_flat = target.view(-1)
    # print(outputs_flat.shape, target_flat.shape)
    
    loss = cross_entropy(outputs_flat, target_flat)
    print("loss:", loss, f"{total_batches-batches_remaining}/{total_batches}")

    loss.backward()

    optimizer.step()


torch.save(model.state_dict(), "research/weights/eric_ai_v2_1.pt")
