from research.tokenizer.tokenizer_v1 import read_vocab_json
from research.tokenizer import tokenize2
import torch

from research.models.mlp_v2 import DeepNarrow
corpus_path = "data/corpus_v1.txt"
vocab_path = "research/tokenizer/vocab_v1.json"
weight_path = "research/weights/eric_ai_v2_1.pt"

# initialize model

vocab_size = len(
    read_vocab_json(
        path=vocab_path
    )["vocab"]
)

model = DeepNarrow(vocab_size=vocab_size)
model.load_state_dict(torch.load(weight_path))
model.eval()

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")

usr_input = input("Prompt: ")
tokenized_input = tokenize2(input=usr_input, vocab_path=vocab_path)

output = []
start_idx = 0
vocab = read_vocab_json(
    path=vocab_path
)["vocab"]
vocab_map = {v: k for k, v in vocab.items()}

with torch.no_grad():
    for _ in range(50):

        input_tokens = tokenized_input[-8:]
        print("input tokens", input_tokens)
        input = torch.tensor(data=input_tokens, dtype=torch.long).unsqueeze(0)
        # input = input.unsqueeze(dim=0)

        # logits shape: (1, current_sequence_length, vocab_size)
        logits = model(input)

        next_token_logits = logits[0, -1, :]

        probs = torch.softmax(next_token_logits, dim=-1)
        next_token_idx = torch.multinomial(probs, num_samples=1).item()
        # next_token_idx = torch.argmax(probs, dim=-1).item()
        
        next_token = vocab_map[next_token_idx]

        tokenized_input.append(next_token_idx)
        output.append(next_token)

print("output:", output)

