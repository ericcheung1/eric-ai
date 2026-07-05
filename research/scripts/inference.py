from research.tokenizer.tokenizer_v1 import read_vocab_json
from research.tokenizer import tokenize2
from research.models.mlp_v1 import MyModel
import torch

corpus_path = "data/corpus_v1.txt"
vocab_path = "research/tokenizer/vocab_v1.json"
model_path = "research/weights/eric_ai_v1_2.pt"

# initialize model

vocab_size = len(
    read_vocab_json(
        path=vocab_path
    )["vocab"]
)

model = MyModel(vocab_size=vocab_size)
model.load_state_dict(torch.load(model_path))
model.eval()

usr_input = input("Prompt: ")
tokenized_input = tokenize2(input=usr_input, vocab_path=vocab_path)

output = []
start_idx = 0
vocab = read_vocab_json(
    path=vocab_path
)["vocab"]
vocab_map = {v: k for k, v in vocab.items()}

with torch.no_grad():
    for _ in range(len(tokenized_input)):

        input_tokens = tokenized_input[start_idx: start_idx + 8]
        input = torch.tensor(data=input_tokens, dtype=torch.long)
        input = input.unsqueeze(dim=0)

        logits = model(input)

        softmax = torch.softmax(logits, dim=-1)
        next_token_idx = torch.argmax(softmax, dim=-1).item()

        next_token = vocab_map[next_token_idx]
        tokenized_input.append(next_token_idx)
        start_idx+=1
        output.append(next_token)

print("output:", " ".join(output))