import random
import torch
import torch.nn as nn
import torch.nn.functional


class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hidden_dim, dropout=0.1):
        super(Encoder, self).__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        #src shape: [batch_size, src_len]
        embedded_tokens = self.embedding(src)
        embedded = self.dropout(embedded_tokens)  #[batch_size, src_len, emb_dim]

        encoder_outputs, hidden = self.rnn(embedded)
        #encoder_outputs shape: [batch_size, src_len, hidden_dim]
        #hidden shape: [1, batch_size, hidden_dim]

        return encoder_outputs, hidden


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        super(BahdanauAttention, self).__init__()
        self.W_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.V = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        #hidden shape: [1, batch_size, hidden_dim] -> permute to [batch_size, 1, hidden_dim]
        query = hidden.permute(1, 0, 2)
        #encoder_outputs (keys) shape: [batch_size, src_len, hidden_dim]

        #calculate alignment score step-by-step: V * tanh(W_q(query) + W_k(keys))
        query_transformed = self.W_query(query)
        key_transformed = self.W_key(encoder_outputs)
        summed = query_transformed + key_transformed
        activated = torch.tanh(summed)
        #[batch_size, src_len, 1]
        score = self.V(activated)  

        attention_weights = torch.nn.functional.softmax(score, dim=1)  

        #compute weighted sum of encoder outputs (context vector)
        attention_weights_transposed = attention_weights.transpose(1, 2)
        context = torch.bmm(attention_weights_transposed, encoder_outputs)
        #context shape: [batch_size, 1, hidden_dim]

        return context, attention_weights


class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hidden_dim, attention, dropout=0.1):
        super(Decoder, self).__init__()
        self.output_dim = output_dim
        self.attention = attention
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim + hidden_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(emb_dim + hidden_dim + hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, encoder_outputs):
        #input shape: [batch_size] -> turn to [batch_size, 1]
        if input.dim() == 1:
            input = input.unsqueeze(1)

        embedded_tokens = self.embedding(input)
        embedded = self.dropout(embedded_tokens)  
        #[batch_size, 1, emb_dim]

        #compute context vector using Bahdanau attention
        attention_result = self.attention(hidden, encoder_outputs)
        context = attention_result[0]  

        #combine embedded target word + attention context vector for GRU input
        #[batch_size, 1, emb_dim + hidden_dim]
        rnn_input = torch.cat((embedded, context), dim=2)  

        #output: [batch_size, 1, hidden_dim]
        output, hidden = self.rnn(rnn_input, hidden)  

        #concatenate output, context, and embedding to predict next token
        prediction_input = torch.cat((output, context, embedded), dim=2)
        fc_output = self.fc_out(prediction_input)
        prediction = fc_output.squeeze(1)

        return prediction, hidden


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super(Seq2Seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        #src shape: [batch_size, src_len]
        #trg shape: [batch_size, trg_len]
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim

        #tensor to store decoder outputs directly initialized on target device
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size, device=self.device)

        #encode source sequence
        encoder_outputs, hidden = self.encoder(src)

        #first input to decoder is <SOS> token (column 0 of target batch)
        input = trg[:, 0]

        for t in range(1, trg_len):
            output, hidden = self.decoder(input, hidden, encoder_outputs)
            outputs[:, t] = output

            #teacher forcing logic using explicit conditional statements
            random_value = random.random()
            if random_value < teacher_forcing_ratio:
                input = trg[:, t]
            else:
                top1 = torch.argmax(output, dim=1)
                input = top1

        return outputs

class DecoderNoAttention(nn.Module):
    #baseline GRU Decoder without the Bahdanau Attention
    def __init__(self, output_dim, emb_dim, hidden_dim, dropout=0.1):
        super(DecoderNoAttention, self).__init__()
        self.output_dim = output_dim
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, encoder_outputs=None):
        #input shape: [batch_size] -> turn to [batch_size, 1]
        if input.dim() == 1:
            input = input.unsqueeze(1)

        embedded_tokens = self.embedding(input)
        #[batch_size, 1, emb_dim]
        embedded = self.dropout(embedded_tokens)  

        #standard GRU forward step without context vectors/attention
        #output: [batch_size, 1, hidden_dim]
        output, hidden = self.rnn(embedded, hidden)  

        #predict next token directly from GRU output
        #[batch_size, output_dim]
        prediction = self.fc_out(output.squeeze(1))  

        return prediction, hidden
