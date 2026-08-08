import random
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, pad_id):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.rnn = nn.LSTM(emb_dim, hid_dim, batch_first=True, bidirectional=True)
        # project the two directions' final states down to decoder hidden size
        self.fc_h = nn.Linear(hid_dim * 2, hid_dim)
        self.fc_c = nn.Linear(hid_dim * 2, hid_dim)

    def forward(self, src):
        emb = self.embedding(src)                    # (B, S, emb)
        outputs, (h, c) = self.rnn(emb)              # outputs: (B, S, 2*hid)
        # combine forward/backward final layer states -> (B, hid)
        h = torch.tanh(self.fc_h(torch.cat([h[0], h[1]], dim=1)))
        c = torch.tanh(self.fc_c(torch.cat([c[0], c[1]], dim=1)))
        return outputs, (h.unsqueeze(0), c.unsqueeze(0))


class BahdanauAttention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.W = nn.Linear(hid_dim, hid_dim)          # decoder state
        self.U = nn.Linear(hid_dim * 2, hid_dim)      # encoder outputs
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, dec_h, enc_outputs, mask):
        # dec_h: (B, hid)  enc_outputs: (B, S, 2*hid)  mask: (B, S) True=real
        dec = self.W(dec_h).unsqueeze(1)              # (B, 1, hid)
        enc = self.U(enc_outputs)                     # (B, S, hid)
        scores = self.v(torch.tanh(dec + enc)).squeeze(2)   # (B, S)
        scores = scores.masked_fill(~mask, float("-inf"))   # ignore pad
        weights = F.softmax(scores, dim=1)            # (B, S)
        context = torch.bmm(weights.unsqueeze(1), enc_outputs).squeeze(1)  # (B, 2*hid)
        return context


class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, pad_id, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.attn = BahdanauAttention(hid_dim) if use_attention else None
        # decoder input = embedding (+ context if attending)
        ctx = hid_dim * 2 if use_attention else 0
        self.rnn = nn.LSTM(emb_dim + ctx, hid_dim, batch_first=True)
        self.fc_out = nn.Linear(hid_dim, vocab_size)

    def forward(self, token, hidden, enc_outputs, mask):
        # token: (B,)  one step
        emb = self.embedding(token).unsqueeze(1)      # (B, 1, emb)
        if self.use_attention:
            dec_h = hidden[0].squeeze(0)              # (B, hid)
            context = self.attn(dec_h, enc_outputs, mask)   # (B, 2*hid)
            rnn_in = torch.cat([emb, context.unsqueeze(1)], dim=2)
        else:
            rnn_in = emb
        out, hidden = self.rnn(rnn_in, hidden)        # out: (B, 1, hid)
        logits = self.fc_out(out.squeeze(1))          # (B, vocab)
        return logits, hidden


class Seq2Seq(nn.Module):
    def __init__(self, fr_vocab_size, en_vocab_size, pad_id,
                 emb_dim=256, hid_dim=512, use_attention=True):
        super().__init__()
        self.pad_id = pad_id
        self.encoder = Encoder(fr_vocab_size, emb_dim, hid_dim, pad_id)
        self.decoder = Decoder(en_vocab_size, emb_dim, hid_dim, pad_id, use_attention)
        self.en_vocab_size = en_vocab_size

    def forward(self, src, tgt, teacher_forcing=0.5):
        # src: (B, S)  tgt: (B, T) including <sos>..<eos>
        B, T = tgt.shape
        mask = src != self.pad_id
        enc_outputs, hidden = self.encoder(src)

        outputs = torch.zeros(B, T, self.en_vocab_size, device=src.device)
        token = tgt[:, 0]                             # <sos>
        for t in range(1, T):
            logits, hidden = self.decoder(token, hidden, enc_outputs, mask)
            outputs[:, t] = logits
            teacher = random.random() < teacher_forcing
            token = tgt[:, t] if teacher else logits.argmax(1)
        return outputs


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(42)
    B, S, T = 4, 10, 12
    fr_size, en_size, pad = 6479, 5924, 0
    src = torch.randint(1, fr_size, (B, S))
    tgt = torch.randint(1, en_size, (B, T))

    for attn in (True, False):
        m = Seq2Seq(fr_size, en_size, pad, use_attention=attn)
        out = m(src, tgt)
        tag = "with attention" if attn else "no attention  "
        print(f"{tag} | out {tuple(out.shape)} | params {count_params(m):,}")
    print("model OK — both variants run; ablation is the use_attention flag.")