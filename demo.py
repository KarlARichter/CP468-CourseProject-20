"""

Required Files: best_model.pt, data/ (run fetch_data.py first if data/ is missing)
Run: python demo.py

"""

import time
import torch

from data_pipeline import load_split, tokenize, build_vocab, SOS, EOS
from model import Seq2Seq

MODEL_PATH = "best_model.pt"

# a few test sentences chosen to show different behaviours
# (indices into the test set: a clean one, an OOV one, a longer one)
DEMO_INDICES = [0, 1, 6, 11]


def greedy_decode(model, src_ids, en_vocab, device, max_len=50):
    model.eval()
    with torch.no_grad():
        src = torch.tensor([src_ids], device=device)
        mask = src != model.pad_id
        enc_outputs, hidden = model.encoder(src)
        token = torch.tensor([en_vocab.stoi[SOS]], device=device)
        out = []
        for _ in range(max_len):
            logits, hidden = model.decoder(token, hidden, enc_outputs, mask)
            token = logits.argmax(1)
            if token.item() == en_vocab.stoi[EOS]:
                break
            out.append(token.item())
    return " ".join(en_vocab.itos[i] for i in out)


def main():
    print("=" * 60)
    print("  CP468 Project Demo - LSTM French->English Translation")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # build the same vocab used in training, then load the trained model
    train = load_split("train")
    test = load_split("test")
    fr_vocab = build_vocab(train, side=0)
    en_vocab = build_vocab(train, side=1)

    model = Seq2Seq(len(fr_vocab), len(en_vocab), fr_vocab.pad_id,
                    use_attention=True).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nLoaded trained LSTM ({n_params:,} parameters) on {device}\n")

    # translate the demo sentences live
    print("-" * 60)
    print("Live LSTM translations (French -> English):")
    print("-" * 60)
    for i in DEMO_INDICES:
        fr, ref = test[i]
        t0 = time.time()
        hyp = greedy_decode(model, fr_vocab.encode(tokenize(fr)), en_vocab, device)
        ms = (time.time() - t0) * 1000
        print(f"\nFrench     : {fr}")
        print(f"Reference  : {ref}")
        print(f"LSTM output: {hyp}")
        print(f"(translated in {ms:.0f} ms)")

    # headline results for the video
    print("\n" + "=" * 60)
    print("  Results summary (full 1000-sentence test set)")
    print("=" * 60)
    print("  LSTM with attention     BLEU 35.47")
    print("  LSTM without attention  BLEU 15.53   (ablation)")
    print("  Gemini 3.1-flash-lite   BLEU 55.50   (pre-computed)")
    print("\n  Attention nearly doubles BLEU and cuts repetition 4x.")
    print("  The LLM leads on quality; the LSTM is tiny, free, and runs offline.")
    print("=" * 60)


if __name__ == "__main__":
    main()