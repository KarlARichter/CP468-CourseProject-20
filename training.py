import time
import torch
import torch.nn as nn

from data_pipeline import SEED
from dataset import get_loaders
from model import Seq2Seq, count_params

# settings
EPOCHS = 10
BATCH_SIZE = 64
LR = 1e-3
USE_ATTENTION = True
SAVE_PATH = "best_model.pt"


def evaluate(model, loader, criterion, device):
    # run over a loader without training, return average loss
    model.eval()
    total = 0
    with torch.no_grad():
        for src, src_lens, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            out = model(src, tgt, teacher_forcing=0.0)  # no teacher forcing at eval
            loss = criterion(out[:, 1:].reshape(-1, out.shape[-1]), tgt[:, 1:].reshape(-1))
            total += loss.item()
    return total / len(loader)


def main():
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    loaders, fr_vocab, en_vocab = get_loaders(batch_size=BATCH_SIZE)
    pad_id = fr_vocab.pad_id

    model = Seq2Seq(len(fr_vocab), len(en_vocab), pad_id, use_attention=USE_ATTENTION).to(device)
    print("params:", f"{count_params(model):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)  # ignore padding in loss

    best_val = float("inf")
    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0
        for src, src_lens, tgt in loaders["train"]:
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad()
            out = model(src, tgt, teacher_forcing=0.5)
            # shift: predict tokens 1..T from the model, compare to real tokens 1..T
            loss = criterion(out[:, 1:].reshape(-1, out.shape[-1]), tgt[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # keep gradients sane
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(loaders["train"])
        val_loss = evaluate(model, loaders["val"], criterion, device)

        # save the model whenever val loss improves
        flag = ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), SAVE_PATH)
            flag = " (saved)"
        print(f"epoch {epoch:2d} | train {train_loss:.3f} | val {val_loss:.3f}{flag}")

    mins = (time.time() - start) / 60
    print(f"done in {mins:.1f} min | best val {best_val:.3f} | saved to {SAVE_PATH}")


if __name__ == "__main__":
    main()