import gzip
import os
import urllib.request

BASE = "https://raw.githubusercontent.com/multi30k/dataset/master/data/task1/raw"

# (remote filename, local filename)
FILES = [
    ("train.fr.gz", "train.fr"),
    ("train.en.gz", "train.en"),
    ("val.fr.gz", "val.fr"),
    ("val.en.gz", "val.en"),
    ("test_2016_flickr.fr.gz", "test.fr"),
    ("test_2016_flickr.en.gz", "test.en"),
]


def main():
    os.makedirs("data", exist_ok=True)
    for remote, local in FILES:
        out_path = os.path.join("data", local)
        if os.path.exists(out_path):
            print(f"skip  {local} (already exists)")
            continue
        url = f"{BASE}/{remote}"
        print(f"fetch {remote} -> data/{local}")
        with urllib.request.urlopen(url) as resp:
            data = gzip.decompress(resp.read())
        with open(out_path, "wb") as f:
            f.write(data)

    # quick integrity check: every split's two sides must match line counts
    for split in ("train", "val", "test"):
        with open(f"data/{split}.fr", encoding="utf-8") as f:
            n_fr = sum(1 for _ in f)
        with open(f"data/{split}.en", encoding="utf-8") as f:
            n_en = sum(1 for _ in f)
        assert n_fr == n_en, f"{split}: fr/en mismatch ({n_fr} vs {n_en})"
        print(f"ok    {split}: {n_fr} aligned pairs")

    print("\ndone. data/ ready for data_pipeline.py")


if __name__ == "__main__":
    main()