import json

def read_raw_corpus(path):
    """Reads raw training corpus as a string."""

    with open(path, "r") as file:
        corpus = file.read()
    
    return corpus


def lowercase(corpus):
    """Turns input into lowercase."""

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
        buffer.append(char.lower())

        if any(sub in "".join(buffer) for sub in url_patterns):
            http_flag = True
        
        if char == " " and http_flag:
            buffer = []
            http_flag = False
            split_corpus.extend("<url> ")
        
        elif char == " " and not http_flag:
            split_corpus.extend(buffer)
            buffer = []
    
    split_corpus = "".join(split_corpus).split(" ")

    return split_corpus


def calc_token_freq(corpus):
    """
    Iterates through list of tokens to calculate frequency, 
    sorted in reverse order. Returns frequency dict.
    """

    freq_dict = {}
    for word in corpus:
        if word not in freq_dict:
            freq_dict.update({f"{word}": 1})
        else:
            freq_dict[word] += 1

    sorted_freq_dict = dict(
        sorted(
            freq_dict.items(), 
            key=lambda item: item[1], 
            reverse=True
        )
    )

    return sorted_freq_dict


def map_token_ids(sorted_freq_dict):
    """
    Assigns ID to token. Returns a dict 
    with token as keys and ID as values.
    """

    id_count = 0
    token_id_dict = {}

    for word, freq in sorted_freq_dict.items():

        if word == "<url>":
            continue

        token_id_dict.update({f"{word}": id_count})
        id_count += 1

    token_id_dict.update({"<url>": id_count})
    id_count+=1
    token_id_dict.update({"<unk>": id_count})

    return token_id_dict


def reverse_token_dict(token_id_dict):
    """
    Reversed token dict into token map. 
    Returns dict with ID as keys and token as values.
    """

    reversed_id_dict = {value: key for key, value in token_id_dict.items()}

    return reversed_id_dict


def save_vocab(path, token_id_dict):
    """Saves vocab into specified path."""

    tokenizer_json = {
        "vocab_size": len(token_id_dict),
        "special_tokens": {
            "<url>": token_id_dict["<url>"],
            "<unk>": token_id_dict["<unk>"]
        },
        "normalization_rules": {
            "lowercase": True,
            "remove_urls": True
        },
        "vocab": token_id_dict
    }

    with open(path, "w") as f:
        json.dump(tokenizer_json, f, indent=2)


def save_token_map(path, reversed_id_dict):
    """Saves token map into specified path."""

    token_map = {
        "vocab_size": len(reversed_id_dict),
        "token_map": reversed_id_dict
    }

    with open(path, "w") as f:
        json.dump(token_map, f, indent=2)

if __name__ == "__main__":
    raw_corpus = read_raw_corpus("data/corpus_v1.txt")
    lower_corpus = lowercase(raw_corpus)
    split_corpus = whitespace_split(lower_corpus)
    freq_dict = calc_token_freq(split_corpus)
    token_id_map = map_token_ids(freq_dict)
    revered_id_map = reverse_token_dict(token_id_map)
    save_vocab("research/tokenizer/vocab_v1.json", token_id_map)
    save_token_map("research/tokenizer/token_map_v1.json", revered_id_map)