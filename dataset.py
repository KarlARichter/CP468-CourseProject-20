import re
from collections import Counter
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

#special Tokens
PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIALS = [PAD, SOS, EOS, UNK]


#data loading & tokenization
def load_split(name):
    #return list of (fr, en) string pairs for a split name from the data directory
    #construct file paths
    fr_path = "data/" + name + ".fr"
    en_path = "data/" + name + ".en"

    #Read French file
    fr_file = open(fr_path, mode="r", encoding="utf-8")
    fr = []
    for line in fr_file:
        fr.append(line.strip())
    fr_file.close()

    #Read English file
    en_file = open(en_path, mode="r", encoding="utf-8")
    en = []
    for line in en_file:
        en.append(line.strip())
    en_file.close()

    #check line counts
    if len(fr) != len(en):
        raise ValueError(
            name + ": fr/en line count mismatch — data is misaligned"
        )

    #combine lines
    aligned_pairs = list(zip(fr, en))

    return aligned_pairs


def tokenize(text):
    #lowercase + split off punctuation
    text = text.lower()
    text = re.sub(r"([.!?,;:'\"()])", r" \1 ", text)
    return text.split()


#vocabulary Class
class Vocab:
    def __init__(self, token_counter, min_freq=2):
        self.itos = list(SPECIALS)
        for tok, count in token_counter.most_common():
            if count >= min_freq:
                self.itos.append(tok)

        self.stoi = {}
        index = 0
        for tok in self.itos:
            self.stoi[tok] = index
            index = index + 1

        self.pad_id = self.stoi[PAD]
        self.unk_id = self.stoi[UNK]

    def encode(self, tokens):
        encoded_tokens = []
        for t in tokens:
            if t in self.stoi:
                token_id = self.stoi[t]
            else:
                token_id = self.unk_id
            encoded_tokens.append(token_id)
        return encoded_tokens

    def __len__(self):
        return len(self.itos)


def build_vocab(pairs, side, min_freq=2):
    #side: 0 for fr, 1 for en. Vocab is built from TRAIN ONLY
    counter = Counter()
    for pair in pairs:
        counter.update(tokenize(pair[side]))
    return Vocab(counter, min_freq=min_freq)


#PyTorch dataset
class TranslationDataset(Dataset):
    def __init__(self, pairs, fr_vocab, en_vocab, max_len=50):
        self.samples = []
        
        sos_fr_id = fr_vocab.stoi[SOS]
        eos_fr_id = fr_vocab.stoi[EOS]
        sos_en_id = en_vocab.stoi[SOS]
        eos_en_id = en_vocab.stoi[EOS]

        for fr_text, en_text in pairs:
            fr_tokens = tokenize(fr_text)
            en_tokens = tokenize(en_text)

            #filter long sequences if needed
            if len(fr_tokens) <= max_len and len(en_tokens) <= max_len:
                src_ids = [sos_fr_id] + fr_vocab.encode(fr_tokens) + [eos_fr_id]
                trg_ids = [sos_en_id] + en_vocab.encode(en_tokens) + [eos_en_id]
                self.samples.append((src_ids, trg_ids))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch, pad_idx):
    #pads batches dynamically to match the longest sequence in the batch
    src_batch, trg_batch = zip(*batch)

    #convert source sequences to tensors
    src_tensors = []
    for s in src_batch:
        tensor_s = torch.tensor(s, dtype=torch.long)
        src_tensors.append(tensor_s)

    src_padded = pad_sequence(
        src_tensors,
        batch_first=True,
        padding_value=pad_idx
    )

    #convert target sequences to tensors
    trg_tensors = []
    for t in trg_batch:
        tensor_t = torch.tensor(t, dtype=torch.long)
        trg_tensors.append(tensor_t)

    trg_padded = pad_sequence(
        trg_tensors,
        batch_first=True,
        padding_value=pad_idx
    )

    return {'src': src_padded, 'trg': trg_padded}
