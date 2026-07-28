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

## Model V1

A deep, position-wise Autoregressive Residual MLP architecture for sequential text prediction. 

- Architecture: 16 residual blocks featuring pre-layer normalization, GELU non-linear activations, and residual connections ($d_{model} = 64$, hidden $d_{ff} = 128$)

- Prediction Objective: Predicts target tokens in parallel across sequences using flattened Cross-Entropy Loss

- Inference Engine: Features a custom autoregressive generation loop using multinomial sampling and a sliding context window

## Try it yourself

To try out the inference loop, download it as a Python package by using command:

```
pip install "git+https://github.com/ericcheung1/eric-ai.git#subdirectory=src/v1" --extra-index-url https://download.pytorch.org/whl/cpu
```

Use the following snippet to get started.

```
import eric_ai

model = eric_ai.initialize_model()
prompt = eric_ai.accept_prompt()
text = eric_ai.generate(model=model, tokenized_input=prompt)

print(text)
```