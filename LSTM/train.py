import math
import os
import time
import torch
import torch.nn as nn
import config
from dataset import get_dataloader
from LSTM.model import LSTM


def train():
    loader, char2idx, _ = get_dataloader()
    vocab_size = len(char2idx)

    model = LSTM(vocab_size=vocab_size).to(config.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)

    os.makedirs(os.path.dirname(config.MODEL_SAVE_PATH_LSTM), exist_ok=True)
    best_loss = float("inf")

    print(f"LSTM Train boshlandi | Qurilma: {config.DEVICE} | Batchlar: {len(loader)}")

    for epoch in range(1, config.EPOCHS + 1):
        start_time = time.time()
        model.train()
        total_loss = 0.0
        max_grad_norm = 0.0

        for step, (x, y) in enumerate(loader, start=1):
            x, y = x.to(config.DEVICE), y.to(config.DEVICE)

            optimizer.zero_grad()
            logits, _ = model(x)  # _ bu yerda (h_n, c_n) korteji
            loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            max_grad_norm = max(max_grad_norm, float(grad_norm))
            optimizer.step()

            total_loss += loss.item()
            if step % 500 == 0:
                print(f"  Epoch {epoch} | Step {step}/{len(loader)} | Loss: {loss.item():.4f}")

        elapsed = time.time() - start_time
        avg_loss = total_loss / len(loader)
        perplexity = math.exp(avg_loss)
        print(
            f"Epoch [{epoch:02d}/{config.EPOCHS}] "
            f"| Avg Loss: {avg_loss:.4f} "
            f"| Perplexity: {perplexity:.2f} "
            f"| Max Grad Norm: {max_grad_norm:.2f} "
            f"| Vaqt: {elapsed:.1f}s"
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
                    "dropout": config.DROPOUT,
                },
                config.MODEL_SAVE_PATH_LSTM,
            )
            print(f"  -> Eng yaxshi LSTM modeli saqlandi: {config.MODEL_SAVE_PATH_LSTM}")


if __name__ == "__main__":
    train()