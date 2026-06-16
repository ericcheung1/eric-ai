## Eric AI - Tiny Language Model

This is an attempt at training a language model. Starting with raw corpus -> tokenizer -> hopefully a functioning LM

Named after yours truely :).

Corpus V1:

- Handpicked 5 Reddit threads and scraped all the comments

Tokenizer V1:

- Split on whitespaces 
- Replace any substring containing "http://" or "https://" with "\<url>" tag