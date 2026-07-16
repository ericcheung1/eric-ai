import src.eric_ai_v1.tokenizer.utils as utils

def tokenize(input, vocab_path):
    """
    Applies tokenizer rules then assigns IDs 
    to the corpus. Returns a list of token IDs.
    """

    lowered_input = utils.lowercase(corpus=input)
    split_input = utils.whitespace_split(corpus=lowered_input)

    vocab_map = utils.read_json(path=vocab_path)

    token_ids = utils.assign_token_ids(
        corpus=split_input, 
        vocab=vocab_map
    )

    return token_ids

