## Eric AI - Tiny Language Models

This is an attempt at training custom and end‑to‑end generative tiny language models. Eric AI and most of its components (tokenizer, dataset, model, training loop, inference loop) are made to understand how language models work at a lower level.


The project includes:

- custom tokenizer

- small conversational dataset

- simple experimental architectures

- manual training loop

- manual inference loop


## Tokenizer V1
A minimal rule‑based tokenizer designed for simplicity and control.

Rules:

- Split on whitespace

- Convert all text to lowercase

- Replace any substring containing "https://" with the `<url>` tag

- `<unk>` tag for unkown tokens

This produces a small, predictable vocabulary suitable for tiny models.