#create for report discussion question

import csv
import sacrebleu
import re

CSV_PATH = "lstm_eval.csv"

def detok(text):
    text = re.sub(r'\s+([.!?,;:\'")])', r'\1', text)
    text = re.sub(r'([(])\s+', r'\1', text)
    return text

# buckets by source sentence length (french tokens)
def bucket(n):
    if n < 10:
        return "short (<10)"
    elif n <= 15:
        return "medium (10-15)"
    else:
        return "long (>15)"

def main():
    rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8")))

    # group hypotheses + references by bucket, then corpus-BLEU each group
    groups = {}
    for r in rows:
        b = bucket(int(r["src_len"]))
        groups.setdefault(b, {"hyps": [], "refs": []})
        groups[b]["hyps"].append(detok(r["lstm"]))
        groups[b]["refs"].append(detok(r["ref"]))

    order = ["short (<10)", "medium (10-15)", "long (>15)"]
    print(f"{'Bucket':<16}{'N':>6}{'BLEU':>8}{'AvgRepeat%':>12}")
    for b in order:
        g = groups[b]
        n = len(g["hyps"])
        bleu = sacrebleu.corpus_bleu(g["hyps"], [g["refs"]]).score
        # repetition rate within this bucket
        reps = sum(1 for r in rows if bucket(int(r["src_len"])) == b and r["repeats"] == "True")
        rep_pct = 100 * reps / n
        print(f"{b:<16}{n:>6}{bleu:>8.2f}{rep_pct:>11.1f}%")

    # overall for reference
    all_h = [detok(r["lstm"]) for r in rows]
    all_r = [detok(r["ref"]) for r in rows]
    print(f"{'overall':<16}{len(rows):>6}{sacrebleu.corpus_bleu(all_h,[all_r]).score:>8.2f}")

if __name__ == "__main__":
    main()