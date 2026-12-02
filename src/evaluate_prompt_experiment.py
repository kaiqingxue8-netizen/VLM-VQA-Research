import json
import csv
import string
import statistics
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_FILE = BASE_DIR / "data/prepared_dataset.json"

PROMPT_FILES = {
    "Direct": BASE_DIR / "results/prompting/direct_predictions.jsonl",
    "Concise": BASE_DIR / "results/prompting/concise_predictions.jsonl",
    "Structured": BASE_DIR / "results/prompting/structured_predictions.jsonl"
}

OUTPUT_FILE = BASE_DIR / "results/prompting/prompt_comparison.csv"

NUMBER_MAP = {
    "zero": "0", "one": "1", "two": "2",
    "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8",
    "nine": "9", "ten": "10"
}

ARTICLES = {"a", "an", "the"}

def normalize_answer(answer):
    answer = answer.lower().strip()
    answer = answer.translate(
        str.maketrans("", "", string.punctuation)
    )

    words = answer.split()
    normalized = []

    for word in words:
        if word not in ARTICLES:
            normalized.append(NUMBER_MAP.get(word, word))

    return " ".join(normalized)


def calculate_vqa_accuracy(prediction, reference_answers):
    prediction = normalize_answer(prediction)

    references = [
        normalize_answer(answer)
        for answer in reference_answers
    ]

    if len(references) != 10:
        raise ValueError(
            f"Expected 10 reference answers, got {len(references)}"
        )

    scores = []

    for i in range(10):
        other_answers = references[:i] + references[i + 1:]

        matches = sum(
            answer == prediction for answer in other_answers
        )

        scores.append(min(1.0, matches / 3.0))

    return statistics.mean(scores)


# Load reference answers from the original prepared dataset.
with open(DATASET_FILE, "r") as f:
    dataset = json.load(f)

reference_map = {
    str(item["question_id"]): item["answers"]
    for item in dataset
}

summary = []
all_results = []

for strategy, filepath in PROMPT_FILES.items():

    print(f"\nEvaluating {strategy}...")

    records = []

    with open(filepath, "r") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    print("Predictions loaded:", len(records))

    if len(records) != 400:
        raise ValueError(
            f"{strategy} has {len(records)} predictions, expected 400."
        )

    scores = []

    for record in records:
        question_id = str(record["question_id"])

        if question_id not in reference_map:
            raise ValueError(
                f"Question ID {question_id} missing from dataset."
            )

        score = calculate_vqa_accuracy(
            record["prediction"],
            reference_map[question_id]
        )

        scores.append(score)

        all_results.append({
            "strategy": strategy,
            "question_id": question_id,
            "prediction": record["prediction"],
            "vqa_accuracy": score
        })

    accuracy = statistics.mean(scores) * 100

    summary.append({
        "strategy": strategy,
        "total_examples": len(records),
        "vqa_accuracy_percent": round(accuracy, 2)
    })

    print(f"{strategy} VQA accuracy: {accuracy:.2f}%")


with open(OUTPUT_FILE, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "strategy",
            "question_id",
            "prediction",
            "vqa_accuracy"
        ]
    )
    writer.writeheader()
    writer.writerows(all_results)


print("\n" + "=" * 45)
print("PROMPT EXPERIMENT RESULTS")
print("=" * 45)

for result in summary:
    print(
        f"{result['strategy']}: "
        f"{result['vqa_accuracy_percent']:.2f}%"
    )

best = max(summary, key=lambda x: x["vqa_accuracy_percent"])

print("\nBest strategy:", best["strategy"])
print(
    "Best accuracy:",
    f"{best['vqa_accuracy_percent']:.2f}%"
)

print("\nDetailed results saved to:", OUTPUT_FILE)
print("\nPrompt evaluation completed!")
