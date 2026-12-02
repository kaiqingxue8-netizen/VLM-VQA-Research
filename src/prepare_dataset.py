
import json
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

QUESTIONS_FILE = DATA_DIR / "selected_questions.json"
ANNOTATIONS_FILE = DATA_DIR / "annotations/v2_mscoco_val2014_annotations.json"
IMAGES_DIR = DATA_DIR / "images"

OUTPUT_FILE = DATA_DIR / "prepared_dataset.json"

# Load selected questions and annotations
with open(QUESTIONS_FILE, "r") as f:
    selected_data = json.load(f)

with open(ANNOTATIONS_FILE, "r") as f:
    annotation_data = json.load(f)

# Handle the selected questions JSON structure
selected_questions = selected_data

# Match annotations by question ID
annotation_lookup = {
    item["question_id"]: item
    for item in annotation_data["annotations"]
}

prepared_data = []
missing_images = []
missing_annotations = []

for question in selected_questions:
    question_id = question["question_id"]
    image_id = question["image_id"]

    image_filename = f"COCO_val2014_{image_id:012d}.jpg"
    image_path = IMAGES_DIR / image_filename

    annotation = annotation_lookup.get(question_id)

    if not image_path.exists():
        missing_images.append(image_filename)
        continue

    if annotation is None:
        missing_annotations.append(question_id)
        continue

    prepared_data.append({
        "question_id": question_id,
        "image_id": image_id,
        "image": str(image_path),
        "question": question["question"],
        "answers": [
            answer["answer"]
            for answer in annotation["answers"]
        ],
        "multiple_choice_answer": annotation["multiple_choice_answer"]
    })

# Save prepared dataset
with open(OUTPUT_FILE, "w") as f:
    json.dump(prepared_data, f, indent=2)

print(f"Selected questions: {len(selected_questions)}")
print(f"Prepared examples: {len(prepared_data)}")
print(f"Missing images: {len(missing_images)}")
print(f"Missing annotations: {len(missing_annotations)}")
print(f"Saved to: {OUTPUT_FILE}")

