import re
import torch
import torch.nn.functional as F
import config
from dataset import load_vocab, encode
from LSTM.model import LSTM


def load_trained_lstm(model_path: str = config.MODEL_SAVE_PATH_LSTM):
    char2idx, idx2char = load_vocab(config.VOCAB_PATH)
    checkpoint = torch.load(model_path, map_location=config.DEVICE, weights_only=True)

    model = LSTM(
        vocab_size=checkpoint["vocab_size"],
        embed_dim=checkpoint["embed_dim"],
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"],
        dropout=checkpoint.get("dropout", 0.0),
    ).to(config.DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, char2idx, idx2char


def generate_text(model, char2idx, idx2char, prompt="o'zbekiston ", length=250, temperature=0.8):
    clean_prompt = re.sub(r"[ʻʼ’‘`´]", "'", prompt.lower())
    input_ids = encode(clean_prompt, char2idx)
    generated = list(clean_prompt)

    with torch.no_grad():
        x = torch.tensor([input_ids], dtype=torch.long, device=config.DEVICE)
        logits, state = model(x)  
        last_logits = logits[0, -1, :]

        for _ in range(length):
            probs = F.softmax(last_logits / temperature, dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1).item()
            generated.append(idx2char[next_idx])

            next_x = torch.tensor([[next_idx]], dtype=torch.long, device=config.DEVICE)
            logits, state = model(next_x, state)  
            last_logits = logits[0, -1, :]

    return "".join(generated)


if __name__ == "__main__":
    model, char2idx, idx2char = load_trained_lstm()
    for temp in [0.5, 0.8, 1.2]:
        print(f"\n=== LSTM | Temperature = {temp} ===")
        print(generate_text(model, char2idx, idx2char, prompt="o'zbekiston ", length=250, temperature=temp))