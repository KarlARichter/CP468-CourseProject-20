

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

from data_pipeline import load_split, tokenize, build_vocab, SOS, EOS


class TranslationDataset(Dataset):
    def __init__(self, pairs, fr_vocab, en_vocab):
        self.pairs = pairs
        self.fr_vocab = fr_vocab
        self.en_vocab = en_vocab
        self.sos = en_vocab.stoi[SOS]
        self.eos = en_vocab.stoi[EOS]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        fr, en = self.pairs[i]
        # source: just the french token ids
        src = self.fr_vocab.encode(tokenize(fr))
        # target: <sos> ... <eos> so the decoder knows where to start/stop
        tgt = [self.sos] + self.en_vocab.encode(tokenize(en)) + [self.eos]
        return torch.tensor(src), torch.tensor(tgt)


def make_collate(pad_id):
    """Pad a batch to equal length. Returns padded tensors + true lengths."""
    def collate(batch):
        srcs, tgts = zip(*batch)
        src_lens = torch.tensor([len(s) for s in srcs])
        src = pad_sequence(srcs, batch_first=True, padding_value=pad_id)
        tgt = pad_sequence(tgts, batch_first=True, padding_value=pad_id)
        return src, src_lens, tgt
    return collate


def get_loaders(batch_size=64):
    """Build vocabs from train, wrap all splits, return loaders + vocabs."""
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")

    fr_vocab = build_vocab(train, side=0)
    en_vocab = build_vocab(train, side=1)
    pad_id = fr_vocab.pad_id  # same pad index for both (specials added identically)

    collate = make_collate(pad_id)
    loaders = {
        "train": DataLoader(TranslationDataset(train, fr_vocab, en_vocab),
                            batch_size=batch_size, shuffle=True, collate_fn=collate),
        "val": DataLoader(TranslationDataset(val, fr_vocab, en_vocab),
                          batch_size=batch_size, shuffle=False, collate_fn=collate),
        "test": DataLoader(TranslationDataset(test, fr_vocab, en_vocab),
                           batch_size=batch_size, shuffle=False, collate_fn=collate),
    }
    return loaders, fr_vocab, en_vocab


if __name__ == "__main__":
    loaders, fr_vocab, en_vocab = get_loaders(batch_size=4)
    src, src_lens, tgt = next(iter(loaders["train"]))
    print("src batch shape:", tuple(src.shape), "(batch, max_src_len)")
    print("tgt batch shape:", tuple(tgt.shape), "(batch, max_tgt_len)")
    print("src lengths     :", src_lens.tolist())
    print("pad id          :", fr_vocab.pad_id)
    print("first tgt row   :", tgt[0].tolist(), "(starts with <sos>, ends <eos>+pad)")
    print("dataset OK — batches padded and ready for the model.")