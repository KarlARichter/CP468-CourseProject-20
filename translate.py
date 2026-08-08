import torch
from dataset import tokenize, SOS, EOS
from model import Encoder, BahdanauAttention, Decoder, Seq2Seq

EMB_DIM = 256
HIDDEN_DIM = 512
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#load checkpoint
checkpoint = torch.load("checkpoints/best_seq2seq_model.pt", map_location=DEVICE)
fr_vocab = checkpoint['fr_vocab']
en_vocab = checkpoint['en_vocab']

enc = Encoder(len(fr_vocab), EMB_DIM, HIDDEN_DIM)
attn = BahdanauAttention(HIDDEN_DIM)
dec = Decoder(len(en_vocab), EMB_DIM, HIDDEN_DIM, attn)
model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

def translate(french_text):
    tokens = tokenize(french_text)
    src_indices = [fr_vocab.stoi[SOS]] + fr_vocab.encode(tokens) + [fr_vocab.stoi[EOS]]
    src_tensor = torch.LongTensor(src_indices).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(src_tensor)
        trg_indices = [en_vocab.stoi[SOS]]

        for _ in range(50):
            trg_tensor = torch.LongTensor([trg_indices[-1]]).to(DEVICE)
            output, hidden = model.decoder(trg_tensor, hidden, encoder_outputs)
            pred_token = output.argmax(1).item()

            if pred_token == en_vocab.stoi[EOS]:
                break

            trg_indices.append(pred_token)

    return " ".join([en_vocab.itos[idx] for idx in trg_indices[1:]])


def main():
    run = True

    while run:
        text = input("\nEnter French sentence (or 'q' to quit): ")
        if text.lower() == 'q':
            run = False
        else:
            print(f"Translation: {translate(text)}")


if __name__ == "__main__":
    main()