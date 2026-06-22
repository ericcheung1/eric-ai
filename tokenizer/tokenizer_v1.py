import tokenizer.vocab_builder_v1 as vb
import json

def read_vocab_json(path):
    with open(path, "r") as file:
        vocab = json.load(file)
    
    return vocab

def assign_token_ids(corpus, vocab):

    token_ids = []
    for word in corpus:

        id = vocab["vocab"].get(word, vocab["vocab"]["<unk>"])

        token_ids.append(id)
            
    return token_ids

if __name__ == "__main__":
    corpus_path = "data/corpus_v1.txt"
    raw_corpus = vb.read_raw_corpus(path=corpus_path)
    lowercase_corpus = vb.lowercase(corpus=raw_corpus)
    split_corpus = vb.whitespace_split(corpus=lowercase_corpus)
    
    vocab = read_vocab_json("tokenizer/vocab_v1.json")
    id_list = assign_token_ids(split_corpus, vocab)
    print(id_list)