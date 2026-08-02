import re
from collections import Counter

import sacrebleu

# ----- reproducibility -----
SEED = 42  # used later once a model exists; fixed here so it's never forgotten

# ----- special tokens -----
PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIALS = [PAD, SOS, EOS, UNK]


def load_split(name):
    """Return list of (fr, en) string pairs for a split name."""
    with open(f"data/{name}.fr", encoding="utf-8") as f:
        fr = [line.strip() for line in f]
    with open(f"data/{name}.en", encoding="utf-8") as f:
        en = [line.strip() for line in f]
    assert len(fr) == len(en), f"{name}: fr/en line count mismatch — data is misaligned"
    return list(zip(fr, en))


def tokenize(text):
    """Lowercase + split off punctuation. Simple and deterministic on purpose.
    A real system might use spaCy/subwords; this keeps the vocab transparent."""
    text = text.lower()
    text = re.sub(r"([.!?,;:'\"()])", r" \1 ", text)  # pad punctuation
    return text.split()


class Vocab:
    def __init__(self, token_counter, min_freq=2):
        # specials first so PAD=0, then frequent tokens
        self.itos = list(SPECIALS)
        for tok, count in token_counter.most_common():
            if count >= min_freq:
                self.itos.append(tok)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD]
        self.unk_id = self.stoi[UNK]

    def encode(self, tokens):
        return [self.stoi.get(t, self.unk_id) for t in tokens]

    def __len__(self):
        return len(self.itos)


def build_vocab(pairs, side, min_freq=2):
    """side: 0 for fr, 1 for en. Vocab is built from TRAIN ONLY (no leakage)."""
    counter = Counter()
    for pair in pairs:
        counter.update(tokenize(pair[side]))
    return Vocab(counter, min_freq=min_freq)


def main():
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")
    print(f"loaded: train={len(train)}  val={len(val)}  test={len(test)}")

    # vocab built on train only, then reused for val/test — this is the anti-leakage rule
    fr_vocab = build_vocab(train, side=0)
    en_vocab = build_vocab(train, side=1)
    print(f"fr vocab: {len(fr_vocab)} types   en vocab: {len(en_vocab)} types")

    # sanity: show one example round-tripped through tokenize + encode
    fr0, en0 = train[0]
    fr_ids = fr_vocab.encode(tokenize(fr0))
    print("\nexample fr :", fr0)
    print("  tokens   :", tokenize(fr0))
    print("  ids      :", fr_ids)
    print("example en :", en0)

    # measure OOV rate on test — this number matters for the report's error analysis
    oov = total = 0
    for _, en in test:
        for t in tokenize(en):
            total += 1
            if t not in en_vocab.stoi:
                oov += 1
    print(f"\ntest-set English OOV rate: {oov/total:.1%}  "
          f"(words the model can never produce correctly)")

    # sacrebleu smoke test: perfect match should score 100, garbage near 0
    refs = [[en for _, en in test[:50]]]      # note the nesting sacrebleu expects
    perfect = [en for _, en in test[:50]]
    wrong = ["banana " * 5 for _ in range(50)]
    print(f"\nsacrebleu check — perfect copy: "
          f"{sacrebleu.corpus_bleu(perfect, refs).score:.1f} (expect 100.0)")
    print(f"sacrebleu check — garbage    : "
          f"{sacrebleu.corpus_bleu(wrong, refs).score:.1f} (expect ~0)")
    print("\npipeline OK — data aligned, vocab built from train only, sacrebleu working.")


if __name__ == "__main__":
    main()