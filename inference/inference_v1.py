import torch
from torch import nn
from tokenizer.tokenizer_v1 import read_vocab_json

vocab = read_vocab_json(path="tokenizer/vocab_v1.json")["vocab"]
vocab_size = len(vocab)
embedding_layer = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=32
)
linear_layer = nn.Linear(256, 64)
linear_layer2 = nn.Linear(64, 128)
output_layer = nn.Linear(128, vocab_size)

checkpoint = torch.load("eric_ai_v1.pt")
embedding_layer.load_state_dict(checkpoint["embedding"])
linear_layer.load_state_dict(checkpoint["linear1"])
linear_layer2.load_state_dict(checkpoint["linear2"])
output_layer.load_state_dict(checkpoint["output"])


flipped_dict = {v: k for k, v in vocab.items()}
# I love the nba and all the players
# So you screwed yourself because you didn’t like a guy That makes no sense at all. I really hope Stevens isn’t putting this out to try and make things better.
import tokenizer as my_tokenizer

usr_input = input("Prompt: ")

tokenized_input = my_tokenizer.tokenize2(
    usr_input, 
    "tokenizer/vocab_v1.json"
)

output = []
start_idx = 0
for _ in range(len(tokenized_input)):
    # print("_", _)
    input_tokens = tokenized_input[start_idx: start_idx + 8]
    # print(input_tokens)
    # print(tokenized_input)
    input_tensor = torch.tensor(
        data=input_tokens, 
        dtype=torch.long
    )
    # print(input_tensor)
    embedding = embedding_layer(input_tensor)
    flattened_embed = embedding.view(1, -1)

    
    layer_1 = linear_layer(flattened_embed)
    layer_2 = linear_layer2(layer_1)
    logits = output_layer(layer_2)
    softmax = torch.softmax(logits, dim=-1)
    next_token_idx = torch.argmax(softmax, dim=-1).item()
    # next_token_idx = torch.randint(0, 1, ())

    next_token = flipped_dict[next_token_idx]
    # tokenized_input.pop(0)
    tokenized_input.append(next_token_idx)
    start_idx += 1


    output.append(next_token)


print("output:", " ".join(output))