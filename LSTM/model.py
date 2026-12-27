import torch
import torch.nn as nn
import config


class LSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = config.EMBEDD_DIM,
        hidden_size: int = config.HIDDEN_SIZE,
        num_layers: int = config.NUM_LAYERS,
        dropout: float = config.DROPOUT,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # dropout faqat num_layers > 1 bo'lganda ishlaydi
        self.lstm = nn.LSTM(
            input_size = embed_dim,
            hidden_size = hidden_size,
            num_layers = num_layers,
            batch_first = True,
            dropout = dropout if num_layers > 1 else 0.0,
        )

        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor] | None = None):
        
        emb = self.embedding(x)
        
        output, (h_n, c_n) = self.lstm(emb, state)

        logits = self.fc(output) 
        return logits, (h_n, c_n)


if __name__ == "__main__":
    model = LSTM(vocab_size=33)
    x = torch.randint(0, 33, (config.BATCH_SIZE, config.SEQ_LEN))
    logits, (h_n, c_n) = model(x)

    print("logits shape:", logits.shape)
    print("h_n shape:   ", h_n.shape)
    print("c_n shape:   ", c_n.shape)
    print(f"Jami parametrlar: {sum(p.numel() for p in model.parameters()):,}")