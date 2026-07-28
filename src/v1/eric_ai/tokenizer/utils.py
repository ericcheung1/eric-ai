import json

def lowercase(corpus):
    """Turns input into lowercase"""

    lower_corpus = corpus.lower()
    return lower_corpus


def whitespace_split(corpus):
    """
    Splits input by whitespaces and replaces tokens 
    containing links. Returns list of tokens.
    """

    url_patterns = ["https://", "[https://", "(https://"]
    split_corpus = []
    buffer = []
    http_flag = False

    for char in corpus:
        # loops through each char and appends to buffer
        buffer.append(char.lower())

        # flips flag if url patterns is in buffer
        if any(sub in "".join(buffer) for sub in url_patterns):
            http_flag = True
        
        # replaces substring with url pattern with url token
        if char == " " and http_flag:
            buffer = []
            http_flag = False
            split_corpus.extend("<url> ")
        
        # splits substring on whitespaces
        elif char == " " and not http_flag:
            split_corpus.extend(buffer)
            buffer = []
    
    split_corpus = "".join(split_corpus).split(" ")

    return split_corpus


def read_json(path):
    """Reads JSON into memory."""
    
    with open(path, "r", encoding="utf-8") as file:
        vocab = json.load(file)
    
    return vocab


def assign_token_ids(corpus, vocab):
    """Assigns token IDs to a corpus."""
    
    token_ids = []
    for word in corpus:

        id = vocab["vocab"].get(word, vocab["vocab"]["<unk>"])

        token_ids.append(id)
            
    return token_ids
