import os
import time
import json
import sacrebleu
import re
from google import genai
from google.genai import types

from data_pipeline import load_split

MODEL_ID = "gemini-3.1-flash-lite"
LIMIT_SAMPLES = 1000   # Total samples to evaluate
BATCH_SIZE = 20       # Translates 5 sentences per API call
REQUEST_DELAY = 2.0  # Seconds between batch requests

def detok(text):
    # same detokenizer used in evaluate.py so LSTM and LLM are scored identically
    text = re.sub(r'\s+([.!?,;:\'")])', r'\1', text)
    text = re.sub(r'([(])\s+', r'\1', text)
    return text

def build_batch_prompt(fr_batch, few_shot_examples=None):
    """Formats a batch of French sentences for structured translation."""
    prompt_parts = [
        "Translate French sentences into English.",
        "Return ONLY a JSON array of strings containing the English translations in the exact same order."
    ]

    if few_shot_examples:
        prompt_parts.append("\nHere are a few translation examples:")
        for fr_ex, en_ex in few_shot_examples:
            prompt_parts.append(f'French: "{fr_ex}" -> English: "{en_ex}"')

    prompt_parts.append("\nFrench sentences to translate:")
    for idx, fr_text in enumerate(fr_batch, start=1):
        prompt_parts.append(f"{idx}. {fr_text}")

    return "\n".join(prompt_parts)


def translate_batch(client, fr_batch, few_shot_examples=None):
    #translates a batch of sentences using the official Gemini Python SDK."""
    prompt_text = build_batch_prompt(fr_batch, few_shot_examples)

    try:
        # Use the SDK's generate_content call with JSON structured output config
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=prompt_text,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            ),
        )

        if response.text:
            translations = json.loads(response.text.strip())

            if isinstance(translations, list) and len(translations) == len(fr_batch):
                return translations, None
            else:
                return [""] * len(fr_batch), f"Length mismatch: got {len(translations)} items, expected {len(fr_batch)}"

        return [""] * len(fr_batch), "Empty response from Gemini API"

    except Exception as e:
        return [""] * len(fr_batch), f"SDK Error: {str(e)}"


def run_evaluation(client, k_shots=0):
    train_pairs = load_split("train")
    test_pairs = load_split("test")[:LIMIT_SAMPLES]

    few_shot_examples = train_pairs[:k_shots] if k_shots > 0 else None

    print(f"\nRunning Evaluation: {MODEL_ID} (k = {k_shots}, batch_size = {BATCH_SIZE})")

    hypotheses = []
    en_references = [pair[1] for pair in test_pairs]
    fr_sentences = [pair[0] for pair in test_pairs]

    for i in range(0, len(fr_sentences), BATCH_SIZE):
        batch_fr = fr_sentences[i : i + BATCH_SIZE]
        batch_num = (i // BATCH_SIZE) + 1
        total_batches = (len(fr_sentences) + BATCH_SIZE - 1) // BATCH_SIZE

        print(f"\n[Batch {batch_num}/{total_batches}] Processing samples {i+1} to {i+len(batch_fr)}:")
        translations, error = translate_batch(client, batch_fr, few_shot_examples)

        if error:
            print(f"Batch Error: {error}")
        else:
            for item_idx, (fr_text, en_pred) in enumerate(zip(batch_fr, translations), start=i + 1):
                print(f"  [{item_idx}/{len(fr_sentences)}]")
                print(f"    French : {fr_text}")
                print(f"    English: {en_pred}")

        hypotheses.extend(translations)
        time.sleep(REQUEST_DELAY)

    with open(f"gemini_k{k_shots}_outputs.txt", "w", encoding="utf-8") as f:
        for h in hypotheses:
            f.write(h + "\n")

    #compute SACREBLEU
    hyps_d = [detok(h) for h in hypotheses]
    refs_d = [detok(r) for r in en_references]
    bleu = sacrebleu.corpus_bleu(hyps_d, [refs_d])

    print(f"\nResult (k={k_shots}) BLEU Score: {bleu.score:.2f}")
    return bleu.score


def main():
    if not os.environ.get("GEMINI_API_KEY"):
        raise ValueError("GEMINI_API_KEY environment variable is not set.")

    #initialize the client (automatically reads GEMINI_API_KEY from environment)
    client = genai.Client()

    #zero-shot (k = 0)
    bleu_zero = run_evaluation(client, k_shots=0)

    #can remove this if not free tier
    print("\n[Cooldown] Waiting 60 seconds between experiment runs...")
    time.sleep(10)

    #few-shot (k = 3)
    bleu_few3 = run_evaluation(client, k_shots=3)

    #can remove this if not free tier
    print("\n[Cooldown] Waiting 60 seconds between experiment runs...")
    time.sleep(10)

    #k = 5
    bleu_few5 = run_evaluation(client, k_shots=5)

    print("\n" + "-" * 45)
    print("LLM Experiment")
    print(f"Zero-shot (k=0) BLEU : {bleu_zero:.2f}")
    print(f"Few-shot  (k=3) BLEU : {bleu_few3:.2f}")
    print(f"Few-shot  (k=5) BLEU : {bleu_few5:.2f}")


if __name__ == "__main__":
    main()