import torch

class ResidualBlock(torch.nn.Module):
    def __init__(self, start_dim, hidden_dim):
        super().__init__()

        self.layer_norm = torch.nn.LayerNorm(start_dim)

        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(start_dim, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_dim, start_dim)
        )

    def forward(self, input):
        return input + self.mlp(self.layer_norm(input))


class DeepNarrow(torch.nn.Module):
    """
    A deep and narrow multilayer perceptron neural network. 
    Containing 16 hidden layers with 128 dimension hidden layers
    """
    def __init__(self, vocab_size, num_layers=16, start_dim = 64, hidden_dim=128):
        super().__init__()
    
        self.vocab_size = vocab_size
        self.embedding = torch.nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=start_dim
        )

        self.hidden_layers = torch.nn.ModuleList([
            ResidualBlock(start_dim, hidden_dim)
            for _ in range(num_layers)
        ])


        self.output_layer = torch.nn.Linear(start_dim, vocab_size)

    def forward(self, input):
        # pass through embedding layer
        input = self.embedding(input)
        # print(input, input.shape)

        # pass through linear layers
        for hidden_layer in self.hidden_layers:
            input = hidden_layer(input)

        logits = self.output_layer(input)
        
        return logits
        
