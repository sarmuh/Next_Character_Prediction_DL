import re
import torch
import torch.functional as F
import config
from dataset import encode, load_vocab
from model import VnRNN

def load_trained_model(model_path: str = config.MODEL_SAVE_PATH):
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


