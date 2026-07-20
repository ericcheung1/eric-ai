import torch
from eric_ai_v1.inference.model import DeepNarrow
from eric_ai_v1.tokenizer import tokenize
from eric_ai_v1.tokenizer.utils import read_json

token_map_path = "eric_ai_v1/tokenizer/token_map_v1.json"
weight_path = "eric_ai_v1/inference/eric_ai_v1.pt"

def accept_prompt():
    """
    Takes user prompt then applies tokenizer. 
    Returns a list containing tokenized input.
    """

    user_input = input("Enter Prompt: ")
    tokenized_prompt = tokenize(input=user_input)

    return tokenized_prompt


def initialize_model(token_map_path=token_map_path, weight_path=weight_path):
    """
    Initializes trained model with path to token map and 
    trained weight file. Returns a initialized model object.
    """
    
    vocab_size = read_json(path=token_map_path)["vocab_size"]

    model = DeepNarrow(vocab_size=vocab_size)
    model.load_state_dict(torch.load(weight_path))
    model.eval()

    return model


def generate(model, tokenized_input, token_map_path=token_map_path, max_generation=50):
    """
    Takes a model, tokenized input, and token map to 
    generate text. Returns a list of generated tokens.
    """

    token_map = read_json(path=token_map_path)
    output = []

    with torch.no_grad():
        for _ in range(max_generation):

            input_tokens = tokenized_input[-8:]
            print("input tokens", input_tokens)
            input = torch.tensor(data=input_tokens, dtype=torch.long).unsqueeze(0)
            # input = input.unsqueeze(dim=0)

            # logits shape: (1, current_sequence_length, vocab_size)
            logits = model(input)

            # takes last generated logit, model was trained to generate 8 token at once
            next_token_logits = logits[0, -1, :]

            probs = torch.softmax(next_token_logits, dim=-1)
            next_token_idx = torch.multinomial(probs, num_samples=1).item()
            # next_token_idx = torch.argmax(probs, dim=-1).item()
            
            next_token = token_map["token_map"][str(next_token_idx)]

            tokenized_input.append(next_token_idx)
            output.append(next_token)

    return output
