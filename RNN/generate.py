import re
import torch
import torch.nn.functional as F
import config
from dataset import encode, load_vocab
from model import VnRNN

def load_trained_model(model_path: str = config.MODEL_SAVE_PATH_RNN):
    char2idx, idx2char = load_vocab()
    checkpoint = torch.load(model_path, map_location=config.DEVICE, weights_only=True)

    model = VnRNN(
        emb_dim=checkpoint['embed_dim'],
        vocab_size=checkpoint['vocab_size'],
        num_layers=checkpoint['num_layers'],
        hidden_size = checkpoint['hidden_size']
    ).to(config.DEVICE)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model, char2idx, idx2char


def generate_text(
    model: VnRNN, 
    char2idx: dict, 
    idx2char: dict, 
    prompt: str = "salom ", 
    length: int = 200, 
    temp: float = 0.8) -> str:
    """
    Generate qilish funksiyasi
    """
        
    cl_prompt  = re.sub(r"[ʻʼ’‘`´]", "'", prompt.lower())
    input_idx = encode(cl_prompt, char2idx)

    generated = list(cl_prompt)

    with torch.no_grad():
        x = torch.tensor([input_idx], dtype=torch.long, device=config.DEVICE)
        logit, h = model(x)
        last_logit = logit[0, -1, :]

        for _ in range(length):
            probs = F.softmax(last_logit / temp,  dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1).item()
            generated.append(idx2char[next_idx])

            next_idx = torch.tensor([[next_idx]], dtype=torch.long, device=config.DEVICE)
            logit, h = model(next_idx, h)
            last_logit = logit[0, -1, :]
            
    return "".join(generated)
if __name__ == "__main__":
    model, char2idx, idx2char = load_trained_model()

    for temp in [0.5, 0.8, 1.2]:
        print(f"\n=== Temperature = {temp} ===")
        text = generate_text(
            model,
            char2idx,
            idx2char,
            prompt="o'zbekiston ",
            length=250,
            temp=temp,
         )
        print(text)
            

            
            
    