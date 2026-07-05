import json


def read_raw_corpus(path):
    with open(path, "r") as file:
        corpus = file.read()
    
    return corpus

def lowercase(corpus):
    lower_corpus = corpus.lower()

    return lower_corpus

with open("data/corpus_v1.txt", "r") as file:
    corpus = file.read()


# spliting by whitespace and lowercasing
url_patterns = ["https://", "[https://", "(https://"]

cleaned_corpus = []
buffer = []
http_flag = False

for char in corpus:
    buffer.append(char.lower())

    if any(sub in "".join(buffer) for sub in url_patterns):
        http_flag = True
    
    if char == " " and http_flag:
        buffer = []
        http_flag = False
        cleaned_corpus.extend("<url> ")
    
    elif char == " " and not http_flag:
        cleaned_corpus.extend(buffer)
        buffer = []

corpus_2 = "".join(cleaned_corpus).split(" ")
print("\n\n" + "cleaned corpus:", corpus_2)
print(type(corpus_2))

# frequency of tokens
freq_dict = {}
for word in corpus_2:
    if word not in freq_dict:
        freq_dict.update({f"{word}": 1})
    else:
        freq_dict[word] += 1

print(freq_dict)

# sorting by frequency
sorted_freq_dict = dict(sorted(freq_dict.items(), key=lambda item: item[1], reverse=True))

print("\n\n", sorted_freq_dict)

token_id_dict = {}

# mapping token IDs
id_count = 0
for word, freq in sorted_freq_dict.items():

    if word == "<url>":
        continue

    token_id_dict.update({f"{word}": id_count})
    id_count += 1

token_id_dict.update({"<url>": id_count})
id_count+=1
token_id_dict.update({"<unk>": id_count})

print("\n\n", token_id_dict)

# saving to JSON
tokenizer_json = {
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

with open("tokenizer/tokenizer_v1.json", "w") as f:
    json.dump(tokenizer_json, f, indent=2)