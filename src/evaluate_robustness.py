import json
import csv
import string
import statistics
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "results/robustness"

FILES = {
    "Original": BASE_DIR / "results/prompting/concise_predictions.jsonl",
    "Low resolution": OUTPUT_DIR / "low_resolution_predictions.jsonl",
    "Blurred": OUTPUT_DIR / "blurred_predictions.jsonl"
}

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


def calculate_vqa_accuracy(prediction, references):
    prediction = normalize_answer(prediction)
    references = [normalize_answer(a) for a in references]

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


all_scores = {}
all_results = []

for condition, filepath in FILES.items():

    print(f"\nEvaluating {condition}...")

    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    records = []

    with open(filepath, "r") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    print("Predictions loaded:", len(records))

    if len(records) != 400:
        raise ValueError(
            f"{condition}: expected 400 predictions, got {len(records)}"
        )

    condition_scores = {}

    for record in records:
        question_id = str(record["question_id"])

        if question_id in condition_scores:
            raise ValueError(
                f"Duplicate question ID {question_id} in {condition}"
            )

        score = calculate_vqa_accuracy(
            record["prediction"],
            record["reference_answers"]
        )

        condition_scores[question_id] = score

        all_results.append({
            "condition": condition,
            "question_id": question_id,
            "prediction": record["prediction"],
            "vqa_accuracy": score
        })

    all_scores[condition] = condition_scores


# Check that all conditions contain exactly the same questions.
original_ids = set(all_scores["Original"])

for condition, scores in all_scores.items():
    if set(scores) != original_ids:
        raise ValueError(
            f"Question IDs do not match between Original and {condition}"
        )


# Calculate overall accuracy and change from original.
summary = []

original_accuracy = statistics.mean(
    all_scores["Original"].values()
) * 100

for condition, scores in all_scores.items():

    accuracy = statistics.mean(scores.values()) * 100

    summary.append({
        "condition": condition,
        "total_examples": len(scores),
        "vqa_accuracy_percent": round(accuracy, 2),
        "change_from_original_percentage_points": round(
            accuracy - original_accuracy, 2
        )
    })


# Save detailed per-question results.
csv_file = OUTPUT_DIR / "robustness_comparison.csv"

with open(csv_file, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "condition",
            "question_id",
            "prediction",
            "vqa_accuracy"
        ]
    )
    writer.writeheader()
    writer.writerows(all_results)


# Save summary.
summary_file = OUTPUT_DIR / "robustness_summary.json"

with open(summary_file, "w") as f:
    json.dump(summary, f, indent=4)


print("\n" + "=" * 50)
print("VISUAL ROBUSTNESS RESULTS")
print("=" * 50)

for result in summary:
    print(
        f"{result['condition']}: "
        f"{result['vqa_accuracy_percent']:.2f}% "
        f"({result['change_from_original_percentage_points']:+.2f} "
        f"percentage points)"
    )

print("\nFiles saved:")
print(csv_file)
print(summary_file)

print("\nRobustness evaluation completed!")
