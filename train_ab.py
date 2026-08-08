import math
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import load_split, build_vocab, TranslationDataset, collate_fn
from model import Encoder, DecoderNoAttention, Seq2Seq

#configuration
EMB_DIM = 256
HIDDEN_DIM = 512
BATCH_SIZE = 64
LEARNING_RATE = 0.001
N_EPOCHS = 15
CLIP = 1.0
MAX_LEN = 50
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


#baseline Non-Attention Decoder for Ablation
class DecoderNoAttention(nn.Module):
    #Standard GRU Decoder without Bahdanau attention mechanism
    def __init__(self, output_dim, emb_dim, hidden_dim, dropout=0.1):
        super(DecoderNoAttention, self).__init__()
        self.output_dim = output_dim
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, encoder_outputs=None):
        # input shape: [batch_size] -> unsqueeze to [batch_size, 1]
        if input.dim() == 1:
            input = input.unsqueeze(1)

        embedded = self.dropout(self.embedding(input))  # [batch_size, 1, emb_dim]
        output, hidden = self.rnn(embedded, hidden)       # [batch_size, 1, hidden_dim]
        prediction = self.fc_out(output.squeeze(1))       # [batch_size, output_dim]

        return prediction, hidden


def train_epoch(model, iterator, optimizer, criterion, clip, teacher_forcing_ratio):
    model.train()
    epoch_loss = 0

    for batch in iterator:
        src = batch['src'].to(DEVICE)
        trg = batch['trg'].to(DEVICE)

        optimizer.zero_grad()

        output = model(src, trg, teacher_forcing_ratio=teacher_forcing_ratio)

        output_dim = output.shape[-1]
        output = output[:, 1:].reshape(-1, output_dim)
        trg = trg[:, 1:].reshape(-1)

        loss = criterion(output, trg)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        epoch_loss += loss.item()

    return epoch_loss / len(iterator)


def evaluate(model, iterator, criterion):
    model.eval()
    epoch_loss = 0

    with torch.no_grad():
        for batch in iterator:
            src = batch['src'].to(DEVICE)
            trg = batch['trg'].to(DEVICE)

            output = model(src, trg, teacher_forcing_ratio=0.0)

            output_dim = output.shape[-1]
            output = output[:, 1:].reshape(-1, output_dim)
            trg = trg[:, 1:].reshape(-1)

            loss = criterion(output, trg)
            epoch_loss += loss.item()

    return epoch_loss / len(iterator)


def main():
    start_time = time.time()
    print(f"[ABLATION STUDY] Training Seq2Seq WITHOUT Attention on device: {DEVICE}")

    if not os.path.exists("data/train.fr"):
        raise FileNotFoundError("Data files not found in data/. Run 'python fetch_data.py' first.")

    print("Loading data splits...")
    train_pairs = load_split("train")
    val_pairs = load_split("val")

    print("Building vocabularies...")
    fr_vocab = build_vocab(train_pairs, side=0)
    en_vocab = build_vocab(train_pairs, side=1)

    train_dataset = TranslationDataset(train_pairs, fr_vocab, en_vocab, max_len=MAX_LEN)
    val_dataset = TranslationDataset(val_pairs, fr_vocab, en_vocab, max_len=MAX_LEN)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, fr_vocab.pad_id),
        pin_memory=True if DEVICE.type == 'cuda' else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, fr_vocab.pad_id),
        pin_memory=True if DEVICE.type == 'cuda' else False
    )

    # Instantiate Non-Attention Architecture
    enc = Encoder(len(fr_vocab), EMB_DIM, HIDDEN_DIM)
    dec = DecoderNoAttention(len(en_vocab), EMB_DIM, HIDDEN_DIM)
    model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Trainable Parameters (No Attention): {total_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(ignore_index=en_vocab.pad_id)

    checkpoint_path = "checkpoints/ablation_seq2seq_model.pt"
    start_epoch = 0
    best_val_loss = float('inf')

    if os.path.exists(checkpoint_path):
        print(f"Loading ablation checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        best_val_loss = checkpoint.get('val_loss', float('inf'))
        start_epoch = checkpoint['epoch'] + 1
        print(f"Resuming ablation training from Epoch {start_epoch + 1}...")

    print("\nStarting Ablation Training Loop...")
    for epoch in range(start_epoch, N_EPOCHS):
        epoch_start = time.time()
        tf_ratio = max(0.2, 0.7 - (epoch * 0.05))

        train_loss = train_epoch(model, train_loader, optimizer, criterion, CLIP, tf_ratio)
        val_loss = evaluate(model, val_loader, criterion)

        mins, secs = divmod(time.time() - epoch_start, 60)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs("checkpoints", exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'fr_vocab': fr_vocab,
                'en_vocab': en_vocab,
                'val_loss': val_loss
            }, checkpoint_path)
            saved_msg = "| Saved Best Ablation Model"
        else:
            saved_msg = ""

        print(f"Epoch {epoch+1:02d}/{N_EPOCHS:02d} | Time: {int(mins)}m {int(secs)}s {saved_msg}")
        print(f"\tTrain Loss: {train_loss:.3f} | Train PPL: {math.exp(train_loss):7.3f}")
        print(f"\t Val. Loss: {val_loss:.3f} |  Val. PPL: {math.exp(val_loss):7.3f}")

    total_min, total_sec = divmod(time.time() - start_time, 60)
    print(f"\nAblation training completed in {int(total_min)}m {int(total_sec)}s.")


if __name__ == "__main__":
    main()