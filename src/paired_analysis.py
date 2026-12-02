
import csv
import json
import random
import re
import string
import statistics
from pathlib import Path

import numpy as np

# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "results/paired_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Direct": BASE_DIR / "results/prompting/direct_predictions.jsonl",
    "Concise": BASE_DIR / "results/prompting/concise_predictions.jsonl",
    "Structured": BASE_DIR / "results/prompting/structured_predictions.jsonl",
    "Original": BASE_DIR / "results/prompting/concise_predictions.jsonl",
    "Low resolution": BASE_DIR / "results/robustness/low_resolution_predictions.jsonl",
    "Blurred": BASE_DIR / "results/robustness/blurred_predictions.jsonl",
}

COMPARISONS = [
    ("Direct", "Concise", "Prompting"),
    ("Direct", "Structured", "Prompting"),
    ("Concise", "Structured", "Prompting"),
    ("Original", "Low resolution", "Image robustness"),
    ("Original", "Blurred", "Image robustness"),
]

BOOTSTRAP_ITERATIONS = 10000
PERMUTATION_ITERATIONS = 10000
RANDOM_SEED = 42

# --------------------------------------------------
# 2. Answer normalization and VQA scoring
# --------------------------------------------------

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
    words = [
        NUMBER_MAP.get(word, word)
        for word in words if word not in ARTICLES
    ]

    return " ".join(words)


def calculate_vqa_accuracy(prediction, references):
    prediction = normalize_answer(prediction)

    references = [
        normalize_answer(answer)
        for answer in references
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

        scores.append(min(matches / 3.0, 1.0))

    return statistics.mean(scores)


# --------------------------------------------------
# 3. Question type classification
# --------------------------------------------------

YES_NO_STARTERS = {
    "is", "are", "am", "was", "were",
    "do", "does", "did",
    "has", "have", "had",
    "can", "could", "would", "will",
    "should"
}


def question_category(question):
    q = question.lower().strip()

    if q.startswith("how many") or q.startswith("how much"):
        return "Number"

    first_word = q.split()[0] if q.split() else ""

    if first_word in YES_NO_STARTERS:
        return "Yes/No"

    return "Other"


# --------------------------------------------------
# 4. Load files and calculate individual scores
# --------------------------------------------------

print("Loading prediction files...")

data = {}

for condition, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(path)

    records = {}

    with path.open() as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)
            qid = str(record["question_id"])

            if qid in records:
                raise ValueError(
                    f"Duplicate question ID {qid} in {condition}"
                )

            record["vqa_score"] = calculate_vqa_accuracy(
                record["prediction"],
                record["reference_answers"]
            )

            record["category"] = question_category(
                record["question"]
            )

            records[qid] = record

    data[condition] = records
    print(f"{condition}: {len(records)} examples")

# Check that all conditions contain exactly the same questions.
reference_ids = set(data["Direct"].keys())

for condition, records in data.items():
    if set(records.keys()) != reference_ids:
        raise ValueError(
            f"Question IDs do not match for {condition}"
        )

print("\nAll conditions contain the same question IDs.")


# --------------------------------------------------
# 5. Paired bootstrap and permutation tests
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)


def paired_statistics(scores_a, scores_b):
    differences = np.array(scores_b) - np.array(scores_a)
    n = len(differences)

    observed = np.mean(differences)

    # Paired bootstrap confidence interval
    bootstrap_means = []

    for _ in range(BOOTSTRAP_ITERATIONS):
        sample = rng.choice(differences, size=n, replace=True)
        bootstrap_means.append(np.mean(sample))

    ci_low, ci_high = np.percentile(
        bootstrap_means, [2.5, 97.5]
    )

    # Paired sign-flip permutation test
    signs = rng.choice(
        [-1, 1],
        size=(PERMUTATION_ITERATIONS, n)
    )

    permuted_means = np.mean(
        signs * differences,
        axis=1
    )

    p_value = (
        np.sum(np.abs(permuted_means) >= abs(observed)) + 1
    ) / (PERMUTATION_ITERATIONS + 1)

    return {
        "mean_difference": observed * 100,
        "ci_lower": ci_low * 100,
        "ci_upper": ci_high * 100,
        "p_value": p_value,
        "n": n
    }


# --------------------------------------------------
# 6. Overall paired comparisons
# --------------------------------------------------

print("\nCalculating paired comparisons...")

paired_results = []

for condition_a, condition_b, experiment in COMPARISONS:

    ids = sorted(reference_ids)

    scores_a = [
        data[condition_a][qid]["vqa_score"]
        for qid in ids
    ]

    scores_b = [
        data[condition_b][qid]["vqa_score"]
        for qid in ids
    ]

    stats = paired_statistics(scores_a, scores_b)

    consistency = np.mean([
        normalize_answer(
            data[condition_a][qid]["prediction"]
        ) == normalize_answer(
            data[condition_b][qid]["prediction"]
        )
        for qid in ids
    ]) * 100

    accuracy_a = np.mean(scores_a) * 100
    accuracy_b = np.mean(scores_b) * 100

    paired_results.append({
        "experiment": experiment,
        "condition_a": condition_a,
        "condition_b": condition_b,
        "examples": stats["n"],
        "accuracy_a_percent": round(accuracy_a, 2),
        "accuracy_b_percent": round(accuracy_b, 2),
        "mean_paired_difference_pp": round(
            stats["mean_difference"], 3
        ),
        "bootstrap_95ci_lower_pp": round(
            stats["ci_lower"], 3
        ),
        "bootstrap_95ci_upper_pp": round(
            stats["ci_upper"], 3
        ),
        "permutation_p_value": round(
            stats["p_value"], 5
        ),
        "exact_answer_consistency_percent": round(
            consistency, 2
        )
    })


# --------------------------------------------------
# 7. Category-specific performance
# --------------------------------------------------

print("Calculating question-type performance...")

category_results = []

for condition in [
    "Direct", "Concise", "Structured",
    "Original", "Low resolution", "Blurred"
]:
    for category in ["Yes/No", "Number", "Other"]:

        matching = [
            record for record in data[condition].values()
            if record["category"] == category
        ]

        if not matching:
            continue

        category_results.append({
            "experiment_condition": condition,
            "question_category": category,
            "examples": len(matching),
            "vqa_accuracy_percent": round(
                np.mean([
                    record["vqa_score"]
                    for record in matching
                ]) * 100, 2
            )
        })


# --------------------------------------------------
# 8. Save answer consistency results
# --------------------------------------------------

consistency_results = []

for condition_a, condition_b, experiment in COMPARISONS:

    ids = sorted(reference_ids)

    same = 0

    for qid in ids:
        answer_a = normalize_answer(
            data[condition_a][qid]["prediction"]
        )

        answer_b = normalize_answer(
            data[condition_b][qid]["prediction"]
        )

        if answer_a == answer_b:
            same += 1

    consistency_results.append({
        "experiment": experiment,
        "condition_a": condition_a,
        "condition_b": condition_b,
        "identical_answers": same,
        "total_examples": len(ids),
        "consistency_percent": round(
            same / len(ids) * 100, 2
        )
    })


# --------------------------------------------------
# 9. Save results
# --------------------------------------------------

def save_csv(filename, rows):
    if not rows:
        return

    with (OUTPUT_DIR / filename).open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


save_csv("paired_comparisons.csv", paired_results)
save_csv("category_performance.csv", category_results)
save_csv("answer_consistency.csv", consistency_results)

summary = {
    "dataset_examples": len(reference_ids),
    "scoring_method": (
        "Custom VQA leave-one-annotator-out scoring "
        "with basic answer normalization; not official evaluator"
    ),
    "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
    "permutation_iterations": PERMUTATION_ITERATIONS,
    "random_seed": RANDOM_SEED,
    "paired_comparisons": paired_results,
    "category_performance": category_results,
    "answer_consistency": consistency_results
}

with (OUTPUT_DIR / "paired_analysis_summary.json").open("w") as f:
    json.dump(summary, f, indent=4)

# --------------------------------------------------
# 10. Display results
# --------------------------------------------------

print("\n" + "=" * 65)
print("PAIRED EXPERIMENTAL ANALYSIS")
print("=" * 65)

for result in paired_results:
    print(
        f"\n{result['condition_a']} vs {result['condition_b']}"
    )
    print(
        f"Accuracy: {result['accuracy_a_percent']:.2f}% "
        f"vs {result['accuracy_b_percent']:.2f}%"
    )
    print(
        "Paired difference (B - A): "
        f"{result['mean_paired_difference_pp']:+.3f} "
        "percentage points"
    )
    print(
        "95% bootstrap CI: "
        f"[{result['bootstrap_95ci_lower_pp']:.3f}, "
        f"{result['bootstrap_95ci_upper_pp']:.3f}]"
    )
    print(
        f"Permutation p-value: {result['permutation_p_value']}"
    )
    print(
        "Identical answer consistency: "
        f"{result['exact_answer_consistency_percent']:.2f}%"
    )

print("\nFiles saved in:", OUTPUT_DIR)
print("Paired analysis completed.")
