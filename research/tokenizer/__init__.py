import research.tokenizer.vocab_builder_v1 as vb
import research.tokenizer.tokenizer_v1 as tokenizer_v1

def tokenize(corpus_path, vocab_path):
    """Applies tokenizer rules then assigns IDs to the corpus"""
    
    corpus_path = corpus_path
    raw_corpus = vb.read_raw_corpus(path=corpus_path)
    lowercase_corpus = vb.lowercase(corpus=raw_corpus)
    split_corpus = vb.whitespace_split(corpus=lowercase_corpus)
    
    vocab = tokenizer_v1.read_vocab_json(vocab_path)
    id_list = tokenizer_v1.assign_token_ids(split_corpus, vocab)

    return id_list


def tokenize2(input, vocab_path):
    """Applies tokenizer rules then assigns IDs to the corpus"""
    
    # corpus_path = corpus_path
    # raw_corpus = vb.read_raw_corpus(path=corpus_path)
    raw_corpus = input
    lowercase_corpus = vb.lowercase(corpus=raw_corpus)
    split_corpus = vb.whitespace_split(corpus=lowercase_corpus)
    
    vocab = tokenizer_v1.read_vocab_json(vocab_path)
    id_list = tokenizer_v1.assign_token_ids(split_corpus, vocab)

    return id_list