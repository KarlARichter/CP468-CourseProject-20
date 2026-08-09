# CP468 Course Project - Group 20
Sequence-to-Sequence Modelling: LSTM vs LLM

Task: Machine translation, French -> English, on the Multi30k dataset.
We train an LSTM encoder-decoder with attention from scratch, run an
attention-off ablation, and compare against a Gemini LLM baseline.
Primary metric: BLEU (sacrebleu).

## Results (French -> English, 1000-sentence test set)

| Model                        | BLEU  |
|------------------------------|-------|
| LSTM with attention          | 35.47 |
| LSTM without attention       | 15.53 |
| Gemini 3.1-flash-lite        | tbd |

## Setup

Python 3.10+.

    pip install -r requirements.txt

The Gemini baseline also needs an API key set as an environment variable:

    set GEMINI_API_KEY=your_key_here      (Windows)
    export GEMINI_API_KEY=your_key_here   (Mac/Linux)


## How to reproduce

Run in this order:

    python fetch_data.py        # download Multi30k into data/
    python data_pipeline.py     # load, tokenize, build vocab, check sacrebleu
    python training.py          # train the attention model -> best_model.pt
    python translate.py         # translate the test set -> lstm_outputs.txt
    python evaluate.py          # BLEU + per-sentence CSV -> lstm_eval.csv

Ablation (attention off):

    python train_ablation.py       # -> best_model_noattn.pt
    python translate_ablation.py   # -> lstm_noattn_outputs.txt
    python evaluate_ablation.py    # -> lstm_noattn_eval.csv

Extra analysis:

    python lstm_length_analysis.py # BLEU by sentence length, from lstm_eval.csv

LLM baseline:

    python gemini_test.py          # runs both prompt variants, k=0/3/5

Training was done on Google Colab (free T4 GPU); everything else runs fine
on CPU. Random seed is fixed at 42 throughout.

## Files

Code:
- fetch_data.py          download the dataset
- data_pipeline.py       load / tokenize / build vocab / sacrebleu check
- dataset.py             Dataset + padded batching
- model.py               encoder / attention / decoder (use_attention flag)
- training.py            train the attention model
- train_ablation.py      train the no-attention model
- translate.py           greedy-decode the test set (attention model)
- translate_ablation.py  same for the no-attention model
- evaluate.py            BLEU + per-sentence CSV (attention model)
- evaluate_ablation.py   same for the no-attention model
- lstm_length_analysis.py  BLEU by source sentence length
- gemini_test.py         Gemini LLM baseline (two prompt variants)

Generated (not committed):
- best_model.pt, best_model_noattn.pt   trained weights
- lstm_outputs.txt, lstm_noattn_outputs.txt   translations
- lstm_eval.csv, lstm_noattn_eval.csv   per-sentence scores
- gemini_k*_outputs.txt   Gemini translations
- data/                   downloaded by fetch_data.py

## Model

Embedding -> bidirectional LSTM encoder -> Bahdanau attention -> LSTM decoder
-> linear output projection. Standard PyTorch layers only (nn.LSTM,
nn.Embedding); no prebuilt seq2seq pipelines. Embedding dim 256, hidden dim
512. Trained with Adam (lr 1e-3), batch 64, 10 epochs, cross-entropy with
padding masked, gradient clipping 1.0, teacher forcing 0.5, greedy decoding.

Parameters: 14,879,780 (attention), 11,994,660 (no attention).

## Dataset

Multi30k (Task 1), French-English. 29,000 train / 1,014 val / 1,000 test.
Downloaded at runtime by fetch_data.py rather than committed. The text sits
on top of the Flickr30k image dataset; both are provided for non-commercial
research and education. We use only the text, not the images.