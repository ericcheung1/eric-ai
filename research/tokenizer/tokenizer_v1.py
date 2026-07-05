import research.tokenizer.vocab_builder_v1 as vb
import json

def read_vocab_json(path):
    """Reads vocab JSON into memory"""
    
    with open(path, "r") as file:
        vocab = json.load(file)
    
    return vocab


def assign_token_ids(corpus, vocab):
    """Assigns token IDs to a corpus"""
    
    token_ids = []
    for word in corpus:

        id = vocab["vocab"].get(word, vocab["vocab"]["<unk>"])

        token_ids.append(id)
            
    return token_ids

if __name__ == "__main__":
    pass