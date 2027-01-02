import math
import os
import time

import torch
import torch.nn as nn

import config
from dataset import get_dataloader
from GRU.model import GRU


def train():
    # Ma'lumotlarni yuklaymiz 
    loader, char2idx, _ = get_dataloader()
    vocab_size = len(char2idx)

    # Model loss funksiya va optimizer
    model = GRU(vocab_size).to(config.DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)

    os.makedirs(os.path.dirname(config.MODEL_SAVE_PATH_GRU), exist_ok=True)
    best_loss = float("inf")

    print(f"Train boshlandi!! Qurilma: {config.DEVICE}")

    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        total_loss = 0.0
        max_grad_norm = 0.0
        start = time.time()
        
        for step, (x, y) in enumerate(loader, start=1):
            X, y = x.to(config.DEVICE), y.to(config.DEVICE)

            optimizer.zero_grad()
            logit, _ = model(X)
            loss = loss_fn(logit.reshape(-1, vocab_size), y.reshape(-1))
            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(parameters=model.parameters(), max_norm=config.GRAD_CLIP)
            max_grad_norm = max(max_grad_norm, float(grad_norm))

            optimizer.step()
            total_loss += loss.item()

            if step % 500 == 0:
                print(f"Epoch: {epoch} | Step: {step}/{len(loader)} Loss {loss.item():.4f}")

        avg_loss = total_loss / len(loader)
        perplexity = math.exp(avg_loss)
        timee = time.time() - start
        
        print(
            f"Epoch [{epoch:02d}/{config.EPOCHS}] "
            f"| Avg Loss: {avg_loss:.4f} "
            f"| Perplexity: {perplexity:.2f} "
            f"| Max Grad Norm: {max_grad_norm:.2f}"
            f"| Ketgan vaqt: {timee:.2f} sec"
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocab_size": vocab_size,
                    "embed_dim": config.EMBEDD_DIM,
                    "hidden_size": config.HIDDEN_SIZE,
                    "num_layers": config.NUM_LAYERS,
                },
                config.MODEL_SAVE_PATH_GRU
            )
        print("Eng yaxshi model saqlandi!!")
        
if __name__ == "__main__":
    train()

            

    