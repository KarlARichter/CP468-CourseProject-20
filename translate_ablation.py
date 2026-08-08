import torch
from data_pipeline import load_split, tokenize, build_vocab, SOS, EOS
from model import Seq2Seq

MODEL_PATH = "best_model_noattn.pt"
OUT_PATH = "lstm_noattn_outputs.txt"
MAX_LEN = 50  # stop decoding after this many tokens


def greedy_decode(model, src_ids, fr_vocab, en_vocab, device):
    # src_ids: list of french token ids for one sentence
    model.eval()
    with torch.no_grad():
        src = torch.tensor([src_ids], device=device)
        mask = src != model.pad_id
        enc_outputs, hidden = model.encoder(src)
        token = torch.tensor([en_vocab.stoi[SOS]], device=device)
        out_ids = []
        for _ in range(MAX_LEN):
            logits, hidden = model.decoder(token, hidden, enc_outputs, mask)
            token = logits.argmax(1)
            tid = token.item()
            if tid == en_vocab.stoi[EOS]:
                break
            out_ids.append(tid)
    # turn ids back into words, skip specials
    words = [en_vocab.itos[i] for i in out_ids]
    return " ".join(words)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    train = load_split("train")
    test = load_split("test")
    fr_vocab = build_vocab(train, side=0)   # same vocab as training
    en_vocab = build_vocab(train, side=1)

    model = Seq2Seq(len(fr_vocab), len(en_vocab), fr_vocab.pad_id, use_attention=False).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print("loaded", MODEL_PATH)

    outputs = []
    for i, (fr, en) in enumerate(test):
        src_ids = fr_vocab.encode(tokenize(fr))
        hyp = greedy_decode(model, src_ids, fr_vocab, en_vocab, device)
        outputs.append(hyp)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(test)}")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for line in outputs:
            f.write(line + "\n")
    print(f"wrote {len(outputs)} translations to {OUT_PATH}")


if __name__ == "__main__":
    main()