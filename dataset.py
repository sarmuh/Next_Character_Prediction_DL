import json
import os
import torch
from torch.utils.data import Dataset, DataLoader
import config



def build_vocab(text: str, save_path: str = config.VOCAB_PATH):
    """Barcha so'zlarni olib so'zlar lug'atni tuzamiz (vocab).
    """
    # Takrorlanmas so'zlar
    chars = sorted(set(text))

    # Belgidan indeksga va Indeksdan belgiga lug'atini tuzamiz.
    char2idx = {char: idx for idx, char in enumerate(chars)}
    idx2char = {idx: char for char, idx in char2idx.items()}

    # Keyinchalik ishlatish uchun json qilib saqlab olamiz.
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(file=save_path, mode="w", encoding="utf-8") as f:
        json.dump(
            {"char2idx": char2idx, "idx2char" : idx2char},
            f,
            ensure_ascii = False,
            indent = 2        
        )
        
    return char2idx, idx2char

def load_vocab(vocab_path: str = config.VOCAB_PATH):
    """Belgilar lug'atni yuklash
    """
    with open(vocab_path, mode = "r", encoding="utf-8") as f:
        data = json.load(f)
    char2idx = data['char2idx']
    idx2char = {int(idx) : char for idx, char in data['idx2char'].items()}

    return char2idx, idx2char

def encode(text: str, char2idx: dict) -> list[int]:
    return [char2idx[char] for char in text if char in char2idx]

def decode(idxs: list[int], idx2char: dict) -> str:
    return "".join(idx2char[i] for i in idxs)

class CharDataset(Dataset):
    def __init__(self, encoded_text: list[int], seq_len: int):
        self.encoded = torch.tensor(encoded_text, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.encoded) - self.seq_len)

    def __getitem__(self, idx):
        x = self.encoded[idx : idx + self.seq_len]
        y = self.encoded[idx + 1 : idx + self.seq_len + 1]
        return torch.tensor(x, dtype = torch.long), torch.tensor(y, dtype = torch.long)

def get_dataloader():
    with open(config.RAW_TEXT_PATH, mode = "r", encoding="utf-8") as file:
        text = file.read()
        
    char2idx, idx2char = build_vocab(text)
    encoded = encode(text, char2idx)

    dataset = CharDataset(encoded_text=encoded, seq_len=config.SEQ_LEN)
    
    loader = DataLoader(
        dataset=dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=True, 
        drop_last=True)
    return loader, char2idx, idx2char

if __name__ == "__main__":
    loader, char2idx, idx2char = get_dataloader()
    x_batch, y_batch = next(iter(loader))

    print("Vocab size:", len(char2idx))
    print("Jami batchlar soni:", len(loader))
    print("x_batch shape:", x_batch.shape)  
    print("y_batch shape:", y_batch.shape)
    print("X namunasi:", repr(decode(x_batch[0].tolist(), idx2char)))
    print("Y namunasi:", repr(decode(y_batch[0].tolist(), idx2char)))
    
    
    
    
    
    
    
    
    


        


