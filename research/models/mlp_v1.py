import torch

class MyModel(torch.nn.Module):
    """
    A 2 layer multilayer perceptron neural network.
    """
    def __init__(self, vocab_size):
        super().__init__()

        self.vocab_size = vocab_size
        self.embedding = torch.nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=32
        )
        self.linear1 = torch.nn.Linear(256, 64)
        self.relu = torch.nn.ReLU()
        self.linear2 = torch.nn.Linear(64, 128)
        self.output = torch.nn.Linear(128, self.vocab_size)


    def forward(self, input):
        # pass through embedding layer
        input = self.embedding(input)
        input = torch.flatten(
            input=input,
            start_dim=1
        )

        # pass through linear layers
        input = self.relu(self.linear1(input))
        input = self.relu(self.linear2(input))

        logits = self.output(input)

        return logits

