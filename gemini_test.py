import os
import time
import json
import requests
import sacrebleu

from data_pipeline import load_split

MODEL_ID = "gemini-3.1-flash-lite"
LIMIT_SAMPLES = 20   # Total samples to evaluate
BATCH_SIZE = 5       # Translates 5 sentences per API call
REQUEST_DELAY = 7.0  # Seconds between batch requests
MAX_RETRIES = 3


def build_batch_prompt(fr_batch, few_shot_examples=None):
    #formats a batch of French sentences for structured translation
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


def translate_batch(fr_batch, api_key, few_shot_examples=None):
    #translates a batch of sentences in a single API call using JSON mode
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL_ID}:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}
    
    prompt_text = build_batch_prompt(fr_batch, few_shot_examples)
    
    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "responseMimeType": "application/json"
        }
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            res = requests.post(url, json=payload, headers=headers, timeout=(5, 30))

            if res.status_code == 200:
                data = res.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts and "text" in parts[0]:
                        raw_json = parts[0]["text"].strip()
                        translations = json.loads(raw_json)

                        if isinstance(translations, list) and len(translations) == len(fr_batch):
                            return translations, None
                        else:
                            return [""] * len(fr_batch), f"Length mismatch: got {len(translations)} items, expected {len(fr_batch)}"

                return [""] * len(fr_batch), "Empty response or prompt blocked"

            elif res.status_code in (429, 500, 502, 503, 504):
                sleep_time = REQUEST_DELAY * (2 ** (attempt - 1))
                time.sleep(sleep_time)
            else:
                return [""] * len(fr_batch), f"HTTP {res.status_code}: {res.text}"

        except (requests.exceptions.RequestException, json.JSONDecodeError) as e:
            if attempt == MAX_RETRIES:
                return [""] * len(fr_batch), f"Batch request failed: {str(e)}"
            time.sleep(REQUEST_DELAY)

    return [""] * len(fr_batch), "Max retries exceeded"


def run_evaluation(k_shots=0):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")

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
        translations, error = translate_batch(batch_fr, api_key, few_shot_examples)

        if error:
            print(f"Batch Error: {error}")
        else:
            #display full French input and English translation for each sentence
            for item_idx, (fr_text, en_pred) in enumerate(zip(batch_fr, translations), start=i + 1):
                print(f"  [{item_idx}/{len(fr_sentences)}]")
                print(f"    French : {fr_text}")
                print(f"    English: {en_pred}")

        hypotheses.extend(translations)
        time.sleep(REQUEST_DELAY)

    # Compute SACREBLEU
    bleu = sacrebleu.corpus_bleu(hypotheses, [en_references])
    print(f"\nResult (k={k_shots}) BLEU Score: {bleu.score:.2f}")
    return bleu.score


def main():
    # Zero-shot (k = 0)
    bleu_zero = run_evaluation(k_shots=0)

    #this can be removed if above free tier of gemini...
    print("\nWaiting 60 seconds between experiment runs...")
    time.sleep(60)

    # Few-shot (k = 3)
    bleu_few3 = run_evaluation(k_shots=3)

    #this can be removed if above free tier of gemini...
    print("\nWaiting 60 seconds between experiment runs...")
    time.sleep(60)

    # Few-shot (k = 5)
    bleu_few5 = run_evaluation(k_shots=5)

    print("\n" + "-" * 45)
    print("FINAL LLM EXPERIMENT COMPARISON")
    print()
    print(f"Zero-shot (k=0) BLEU : {bleu_zero:.2f}")
    print(f"Few-shot  (k=3) BLEU : {bleu_few3:.2f}")
    print(f"Few-shot  (k=5) BLEU : {bleu_few5:.2f}")


if __name__ == "__main__":
    main()