import math
import os
import re
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import sacrebleu

from dataset import load_split, tokenize, TranslationDataset, collate_fn, SOS, EOS
from model import Encoder, BahdanauAttention, Decoder, Seq2Seq


EMB_DIM = 256
HIDDEN_DIM = 512
BATCH_SIZE = 64
MAX_LEN = 50
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def detokenize(text):
    #removes space-padding around punctuation marks for SacreBLEU
    text = re.sub(r'\s+([.!?,;:\'"])', r'\1', text)
    text = re.sub(r'([(])\s+', r'\1', text)
    return text.strip()


def translate_sentence(sentence, model, fr_vocab, en_vocab, max_len=MAX_LEN):
    model.eval()
    tokens = tokenize(sentence)
    
    sos_id = fr_vocab.stoi[SOS]
    eos_id = fr_vocab.stoi[EOS]
    
    src_ids = [sos_id] + fr_vocab.encode(tokens) + [eos_id]
    src_tensor = torch.tensor(src_ids, dtype=torch.long, device=DEVICE).unsqueeze(0)

    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(src_tensor)
        
        trg_indices = [en_vocab.stoi[SOS]]

        for _ in range(max_len):
            trg_tensor = torch.tensor([trg_indices[-1]], dtype=torch.long, device=DEVICE)
            output, hidden = model.decoder(trg_tensor, hidden, encoder_outputs)
            pred_token = output.argmax(dim=1).item()

            if pred_token == en_vocab.stoi[EOS]:
                break

            trg_indices.append(pred_token)

    #convert word IDs back to tokens (excluding <SOS>)
    pred_tokens = [en_vocab.itos[idx] for idx in trg_indices[1:]]
    return " ".join(pred_tokens)


def evaluate_loss(model, iterator, criterion):
    model.eval()
    epoch_loss = 0

    with torch.no_grad():
        for batch in iterator:
            src = batch['src'].to(DEVICE)
            trg = batch['trg'].to(DEVICE)

            #evaluate with teacher forcing turned off
            output = model(src, trg, teacher_forcing_ratio=0.0)

            output_dim = output.shape[-1]
            output = output[:, 1:].reshape(-1, output_dim)
            trg = trg[:, 1:].reshape(-1)

            loss = criterion(output, trg)
            epoch_loss += loss.item()

    return epoch_loss / len(iterator)


def main():
    checkpoint_path = "checkpoints/best_seq2seq_model.pt"
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Run 'train.py' first.")

    print(f"Loading model checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    #load saved vocab
    fr_vocab = checkpoint['fr_vocab']
    en_vocab = checkpoint['en_vocab']

    #model architecture
    enc = Encoder(len(fr_vocab), EMB_DIM, HIDDEN_DIM)
    attn = BahdanauAttention(HIDDEN_DIM)
    dec = Decoder(len(en_vocab), EMB_DIM, HIDDEN_DIM, attn)
    model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)

    model.load_state_dict(checkpoint['model_state_dict'])
    print("Model loaded successfully.")

    #load Test Data Split
    print("Loading test split...")
    test_pairs = load_split("test")

    #compute Test Loss & Perplexity
    test_dataset = TranslationDataset(test_pairs, fr_vocab, en_vocab, max_len=MAX_LEN)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, fr_vocab.pad_id)
    )

    criterion = nn.CrossEntropyLoss(ignore_index=en_vocab.pad_id)
    test_loss = evaluate_loss(model, test_loader, criterion)
    test_ppl = math.exp(test_loss)

    print("\n" + "-" * 50)
    print("Test Set Quantitative Results")
    print(f"Test Loss       : {test_loss:.4f}")
    print(f"Test Perplexity : {test_ppl:.4f}")

    #generate Translations & Compute SacreBLEU
    print("\nGenerating translations for SacreBLEU evaluation...")
    predictions = []
    raw_references = []

    for fr_text, en_text in test_pairs:
        pred = translate_sentence(fr_text, model, fr_vocab, en_vocab)
        predictions.append(pred)
        raw_references.append(en_text)

    #detokenize strings before scoring to eliminate SacreBLEU warning
    clean_predictions = [detokenize(p) for p in predictions]
    clean_references = [[detokenize(r) for r in raw_references]]

    bleu = sacrebleu.corpus_bleu(clean_predictions, clean_references)
    print(f"SacreBLEU Score  : {bleu.score:.2f}")
    print("=" * 50)

    #print qualitative samples
    print("\nQualitative Samples")
    print("-" * 70)
    sample_indices = [0, 10, 25, 50, 100]
    for idx in sample_indices:
        if idx < len(test_pairs):
            fr_src, en_ref = test_pairs[idx]
            pred_out = predictions[idx]
            print(f"[{idx}] Source (FR) : {fr_src}")
            print(f"     Ref (EN)    : {en_ref}")
            print(f"     Model (EN)  : {pred_out}")
            print("-" * 70)


if __name__ == "__main__":
    main()