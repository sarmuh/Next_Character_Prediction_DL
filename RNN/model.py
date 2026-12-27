import torch
import torch.nn as nn
import config


class VnRNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_layers: int = config.NUM_LAYERS,
        emb_dim: int  = config.EMBEDD_DIM,
        hidden_size: int = config.HIDDEN_SIZE,
        ):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size

        self.emb = nn.Embedding(vocab_size, emb_dim)

        self.rnn = nn.RNN(
            input_size = emb_dim,
            hidden_size = hidden_size,
            num_layers = num_layers,
            nonlinearity = "tanh",
            batch_first = True  
        )
        self.fc = nn.Linear(hidden_size,vocab_size)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None):
        
        emb = self.emb(x)

        output, h_n = self.rnn(emb, h)

        logits = self.fc(output)

        return logits, h_n

if __name__ == "__main__":
    vocab_size = 33
    model = VnRNN(vocab_size=vocab_size)

    # Soxta batch bilan o'lchamlarni tekshiramiz
    x_dummy = torch.randint(0, vocab_size, (config.BATCH_SIZE, config.SEQ_LEN))
    logits, h_n = model(x_dummy)

    print("Kirish x shape:      ", x_dummy.shape)       
    print("Chiqish logits shape:", logits.shape)           
    print("Yashirin h_n shape:  ", h_n.shape)             
    print("--- Ichki matritsalar ---")
    print("Embedding jadvali:   ", model.emb.weight.shape)  
    print("W_xh (weight_ih_l0): ", model.rnn.weight_ih_l0.shape)  
    print("W_hh (weight_hh_l0): ", model.rnn.weight_hh_l0.shape)  
    print("W_hy (fc.weight):    ", model.fc.weight.shape)         

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Jami o'rganiladigan parametrlar: {total_params:,}")
        

        