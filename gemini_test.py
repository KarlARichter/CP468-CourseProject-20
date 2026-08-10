import os
import time
import json
import sacrebleu
from google import genai
from google.genai import types

from data_pipeline import load_split

MODEL_ID = "gemini-3.1-flash-lite"
#total samples to evaluate
LIMIT_SAMPLES = 1000
#translates 5 sentences per API call       
BATCH_SIZE = 20
#seconds between batch requests           
REQUEST_DELAY = 3.0


def build_batch_prompt(fr_batch, few_shot_examples=None, variant=0):
    """
    Formats a batch of French sentences for structured translation using
    one of two distinct prompt variants.
    """
    if variant == 0:
        #variant 0 = Direct
        prompt_parts = [
            "Translate French sentences into English.",
            "Return ONLY a JSON array of strings containing the English translations in the exact same order."
        ]
    elif variant == 1:
        #variant 1 = Persona/Contextual Constraint
        prompt_parts = [
            "You are a professional linguist specializing in French-to-English translation.",
            "Translate the given French sentences into natural, fluent English while preserving original meaning.",
            "Return ONLY a JSON array of strings containing the English translations in the exact same order."
        ]
    else:
        raise ValueError(f"Unknown prompt variant: {variant}")

    if few_shot_examples:
        prompt_parts.append("\nHere are a few translation examples:")
        for fr_ex, en_ex in few_shot_examples:
            prompt_parts.append(f'French: "{fr_ex}" -> English: "{en_ex}"')

    prompt_parts.append("\nFrench sentences to translate:")
    for idx, fr_text in enumerate(fr_batch, start=1):
        prompt_parts.append(f"{idx}. {fr_text}")

    return "\n".join(prompt_parts)


def translate_batch(client, fr_batch, few_shot_examples=None, variant=0):
    #translates a batch of sentences using the Gemini Python SDK
    prompt_text = build_batch_prompt(fr_batch, few_shot_examples, variant=variant)

    try:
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


def run_evaluation(client, k_shots=0, variant=0):
    train_pairs = load_split("train")
    test_pairs = load_split("test")[:LIMIT_SAMPLES]

    few_shot_examples = train_pairs[:k_shots] if k_shots > 0 else None

    print(f"\nRunning Evaluation: {MODEL_ID} | Variant {variant} | k = {k_shots}")

    hypotheses = []
    en_references = [pair[1] for pair in test_pairs]
    fr_sentences = [pair[0] for pair in test_pairs]

    for i in range(0, len(fr_sentences), BATCH_SIZE):
        batch_fr = fr_sentences[i : i + BATCH_SIZE]
        batch_num = (i // BATCH_SIZE) + 1
        total_batches = (len(fr_sentences) + BATCH_SIZE - 1) // BATCH_SIZE

        print(f"\n(Batch {batch_num}/{total_batches}) Processing samples {i+1} to {i+len(batch_fr)}:")
        translations, error = translate_batch(client, batch_fr, few_shot_examples, variant=variant)

        if error:
            print(f"Batch Error: {error}")
        else:
            for number, (fr_text, en_pred) in enumerate(zip(batch_fr, translations), start=i + 1):
                print(f"  ({number}/{len(fr_sentences)})")
                print(f"    French : {fr_text}")
                print(f"    English: {en_pred}")

        hypotheses.extend(translations)
        time.sleep(REQUEST_DELAY)

    # save this run's outputs, named by variant+shot, so files always match the printed score
    out_name = f"gemini_v{variant}_k{k_shots}_outputs.txt"
    with open(out_name, "w", encoding="utf-8") as f:
        for h in hypotheses:
            f.write(h + "\n")

    blanks = sum(1 for h in hypotheses if h.strip() == "")
    bleu = sacrebleu.corpus_bleu(hypotheses, [en_references])
    print(f"\nResult (Variant {variant}, k={k_shots}) BLEU Score: {bleu.score:.2f}  "
          f"(saved {out_name}, blanks: {blanks})")
    return bleu.score


def main():
    if not os.environ.get("GEMINI_API_KEY"):
        raise ValueError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client()

    results = {}

    for variant in [0, 1]:
        results[variant] = {}
        for k in [0, 3, 5]:
            bleu = run_evaluation(client, k_shots=k, variant=variant)
            results[variant][k] = bleu

            print("\nWaiting 30 seconds between experiment runs...")
            time.sleep(30)

    print("\n" + "-" * 50)
    print("LLM Experiment Comparison")
    print(f"{'Shot Count':<12} | {'Variant 0 (Direct)':<20} | {'Variant 1 (Persona)':<20}")
    print("-" * 50)
    for k in [0, 3, 5]:
        score_a = results[0][k]
        score_b = results[1][k]
        print(f"k = {k:<9} | {score_a:<20.2f} | {score_b:<20.2f}")


if __name__ == "__main__":
    main()