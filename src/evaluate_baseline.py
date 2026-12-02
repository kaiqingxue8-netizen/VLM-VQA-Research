
import json
import csv
import re
import string
import statistics
from pathlib import Path

# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "results/baseline/baseline_predictions.jsonl"
CSV_FILE = BASE_DIR / "results/baseline/baseline_evaluation.csv"
SUMMARY_FILE = BASE_DIR / "results/baseline/baseline_summary.json"

# --------------------------------------------------
# 2. Answer normalization
# --------------------------------------------------

NUMBER_MAP = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10"
}

ARTICLES = {"a", "an", "the"}


def normalize_answer(answer):
    answer = answer.lower().strip()

    # Remove punctuation
    answer = answer.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Remove articles and normalize number words
    words = answer.split()

    normalized_words = []

    for word in words:
        if word in ARTICLES:
            continue

        word = NUMBER_MAP.get(word, word)
        normalized_words.append(word)

    return " ".join(normalized_words)


# --------------------------------------------------
# 3. VQA leave-one-out scoring
# --------------------------------------------------

def calculate_vqa_accuracy(prediction, reference_answers):

    normalized_prediction = normalize_answer(prediction)

    normalized_references = [
        normalize_answer(answer)
        for answer in reference_answers
    ]

    if len(normalized_references) != 10:
        raise ValueError(
            f"Expected 10 reference answers, "
            f"got {len(normalized_references)}"
        )

    scores = []

    for index in range(len(normalized_references)):

        other_answers = (
            normalized_references[:index]
            + normalized_references[index + 1:]
        )

        matching_answers = sum(
            answer == normalized_prediction
            for answer in other_answers
        )

        score = min(1.0, matching_answers / 3.0)
        scores.append(score)

    return statistics.mean(scores)


# --------------------------------------------------
# 4. Load predictions
# --------------------------------------------------

print("Loading baseline predictions...")

records = []

with open(INPUT_FILE, "r") as f:
    for line in f:
        if line.strip():
            records.append(json.loads(line))

print("Total predictions loaded:", len(records))


# --------------------------------------------------
# 5. Evaluate predictions
# --------------------------------------------------

results = []

for record in records:

    prediction = record["prediction"]
    reference_answers = record["reference_answers"]

    accuracy = calculate_vqa_accuracy(
        prediction,
        reference_answers
    )

    results.append({
        "question_id": record["question_id"],
        "image_id": record["image_id"],
        "question": record["question"],
        "prediction": prediction,
        "normalized_prediction": normalize_answer(prediction),
        "reference_answers": json.dumps(reference_answers),
        "vqa_accuracy": accuracy,
        "inference_time_seconds": record[
            "inference_time_seconds"
        ]
    })


# --------------------------------------------------
# 6. Calculate overall statistics
# --------------------------------------------------

total = len(results)

if total == 0:
    raise ValueError("No predictions were found.")

overall_accuracy = statistics.mean(
    item["vqa_accuracy"] for item in results
)

average_inference_time = statistics.mean(
    item["inference_time_seconds"] for item in results
)

fully_correct = sum(
    item["vqa_accuracy"] == 1.0 for item in results
)

partially_correct = sum(
    0 < item["vqa_accuracy"] < 1.0 for item in results
)

zero_score = sum(
    item["vqa_accuracy"] == 0.0 for item in results
)


# --------------------------------------------------
# 7. Save individual evaluation results
# --------------------------------------------------

with open(CSV_FILE, "w", newline="") as f:

    fieldnames = list(results[0].keys())

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)


# --------------------------------------------------
# 8. Save summary
# --------------------------------------------------

summary = {
    "model": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
    "dataset": "VQAv2 Validation",
    "total_examples": total,
    "overall_vqa_accuracy_percent": round(
        overall_accuracy * 100, 2
    ),
    "average_inference_time_seconds": round(
        average_inference_time, 4
    ),
    "fully_correct_count": fully_correct,
    "partially_correct_count": partially_correct,
    "zero_score_count": zero_score,
    "scoring_method": (
        "VQA leave-one-annotator-out scoring "
        "with basic answer normalization"
    )
}

with open(SUMMARY_FILE, "w") as f:
    json.dump(summary, f, indent=4)


# --------------------------------------------------
# 9. Display results
# --------------------------------------------------

print("\n" + "=" * 45)
print("BASELINE EVALUATION RESULTS")
print("=" * 45)

print("Total examples:", total)

print(
    f"Overall VQA accuracy: "
    f"{overall_accuracy * 100:.2f}%"
)

print(
    f"Average inference time: "
    f"{average_inference_time:.2f} seconds"
)

print("\nPrediction score distribution:")
print("Fully correct:", fully_correct)
print("Partially correct:", partially_correct)
print("Zero score:", zero_score)

print("\nFiles saved:")
print(CSV_FILE)
print(SUMMARY_FILE)

print("\nBaseline evaluation completed!")
