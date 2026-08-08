import csv
import re
import sacrebleu
from data_pipeline import load_split, tokenize, build_vocab

HYP_PATH = "lstm_noattn_outputs.txt"
CSV_PATH = "lstm_noattn_eval.csv"


def detok(text):
    # undo the tokenizer's punctuation spacing so BLEU is scored on clean text.
    # every system (LSTM + LLM later) gets scored this way for a fair comparison.
    text = re.sub(r'\s+([.!?,;:\'")])', r'\1', text)
    text = re.sub(r'([(])\s+', r'\1', text)
    return text


def has_repetition(text):
    # flag if any word repeats 3+ times in a row (common LSTM failure)
    words = text.split()
    for i in range(len(words) - 2):
        if words[i] == words[i+1] == words[i+2]:
            return True
    return False


def main():
    train = load_split("train")
    test = load_split("test")
    en_vocab = build_vocab(train, side=1)  # to check OOV against training vocab

    with open(HYP_PATH, encoding="utf-8") as f:
        hyps = [line.strip() for line in f]

    srcs = [fr for fr, en in test]
    refs = [en for fr, en in test]
    assert len(hyps) == len(refs), "output count doesn't match test set"

    # detokenize both sides before scoring
    hyps_d = [detok(h) for h in hyps]
    refs_d = [detok(r) for r in refs]

    # corpus BLEU — the headline number
    bleu = sacrebleu.corpus_bleu(hyps_d, [refs_d])
    print(f"corpus BLEU: {bleu.score:.2f}")

    # per-sentence rows for the report's analysis
    rows = []
    for src, ref, hyp in zip(srcs, refs, hyps):
        sent_bleu = sacrebleu.sentence_bleu(detok(hyp), [detok(ref)]).score
        src_len = len(tokenize(src))
        # count source french words that were rare/unknown in training english side
        # (proxy for difficulty; real OOV check is on target, done below on ref)
        ref_toks = tokenize(ref)
        oov = sum(1 for t in ref_toks if t not in en_vocab.stoi)
        len_ratio = len(hyp.split()) / max(len(ref_toks), 1)
        rows.append({
            "src": src,
            "ref": ref,
            "lstm": hyp,
            "src_len": src_len,
            "sent_bleu": round(sent_bleu, 2),
            "ref_oov": oov,
            "len_ratio": round(len_ratio, 2),
            "repeats": has_repetition(hyp),
        })

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote per-sentence CSV to {CSV_PATH}")

    # quick summary for sanity
    avg_len_ratio = sum(r["len_ratio"] for r in rows) / len(rows)
    n_repeat = sum(r["repeats"] for r in rows)
    n_oov = sum(1 for r in rows if r["ref_oov"] > 0)
    print(f"  sentences with repetition: {n_repeat}")
    print(f"  sentences with an OOV reference word: {n_oov}")
    print(f"  avg output/reference length ratio: {avg_len_ratio:.2f}")


if __name__ == "__main__":
    main()