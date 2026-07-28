from .tokenizer.utils import lowercase, whitespace_split, assign_token_ids, read_json
from importlib.resources import files

def tokenize(input):
    """
    Applies tokenizer rules then assigns IDs 
    to the corpus. Returns a list of token IDs.
    """

    tokenizer_dir = files("eric_ai.tokenizer").joinpath("vocab_v1.json")

    lowered_input = lowercase(corpus=input)
    split_input = whitespace_split(corpus=lowered_input)

    vocab_map = read_json(path=tokenizer_dir)

    token_ids = assign_token_ids(
        corpus=split_input, 
        vocab=vocab_map
    )

    return token_ids


import torch
from .inference.model import DeepNarrow


def accept_prompt():
    """
    Takes user prompt then applies tokenizer. 
    Returns a list containing tokenized input.
    """

    user_input = input("Enter Prompt: ")
    tokenized_prompt = tokenize(input=user_input)

    return tokenized_prompt


def initialize_model():
    """
    Initializes trained model with path to token map and 
    trained weight file. Returns a initialized model object.
    """

    weight_path = files("eric_ai.inference").joinpath("eric_ai_v1.pt")
    token_map_path = files("eric_ai.tokenizer").joinpath("token_map_v1.json")

    vocab_size = read_json(path=token_map_path)["vocab_size"]

    model = DeepNarrow(vocab_size=vocab_size)
    model.load_state_dict(torch.load(weight_path))
    model.eval()

    return model


def generate(model, tokenized_input, max_generation=50):
    """
    Takes a model, tokenized input, and token map to 
    generate text. Returns a list of generated tokens.
    """

    token_map_path = files("eric_ai.tokenizer").joinpath("token_map_v1.json")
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

    return " ".join(output).strip()
