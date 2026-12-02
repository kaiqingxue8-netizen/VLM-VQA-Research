import json
import time
import torch
from pathlib import Path
from PIL import Image, ImageFilter

from transformers import AutoProcessor, AutoModelForImageTextToText

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_FILE = BASE_DIR / "data/prepared_dataset.json"
OUTPUT_DIR = BASE_DIR / "results/robustness"

MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"

PROMPT = (
    "Answer the question about the image "
    "using a short, concise answer."
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS = {
    "low_resolution": "low_resolution_predictions.jsonl",
    "blurred": "blurred_predictions.jsonl"
}

print("Loading dataset...")

with open(DATASET_FILE, "r") as f:
    dataset = json.load(f)

print("Total examples:", len(dataset))

print("\nLoading model...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    dtype=torch.float32
).to("mps")

model.eval()

print("Model loaded successfully.")


def modify_image(image, condition):

    original_size = image.size

    if condition == "low_resolution":
        small_size = (
            max(1, original_size[0] // 4),
            max(1, original_size[1] // 4)
        )

        image = image.resize(
            small_size,
            Image.Resampling.BICUBIC
        )

        image = image.resize(
            original_size,
            Image.Resampling.BICUBIC
        )

    elif condition == "blurred":
        image = image.filter(
            ImageFilter.GaussianBlur(radius=2.0)
        )

    return image


for condition, filename in CONDITIONS.items():

    output_file = OUTPUT_DIR / filename

    completed_ids = set()

    if output_file.exists():
        with open(output_file, "r") as f:
            for line in f:
                if line.strip():
                    completed_ids.add(
                        json.loads(line)["question_id"]
                    )

    remaining = [
        item for item in dataset
        if item["question_id"] not in completed_ids
    ]

    print("\n" + "=" * 50)
    print("CONDITION:", condition.upper())
    print("Already completed:", len(completed_ids))
    print("Remaining:", len(remaining))
    print("=" * 50)

    for index, item in enumerate(remaining, start=1):

        image_path = Path(item["image"])

        image = Image.open(image_path).convert("RGB")

        image = modify_image(image, condition)

        prompt = f"{PROMPT}\nQuestion: {item['question']}"

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]
            }
        ]

        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to("mps")

        start_time = time.time()

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=False
            )

        elapsed = time.time() - start_time

        generated_tokens = generated_ids[
            :, inputs["input_ids"].shape[1]:
        ]

        answer = processor.batch_decode(
            generated_tokens,
            skip_special_tokens=True
        )[0].strip()

        result = {
            "question_id": item["question_id"],
            "image_id": item["image_id"],
            "question": item["question"],
            "prediction": answer,
            "reference_answers": item["answers"],
            "condition": condition,
            "inference_time_seconds": elapsed,
            "model": MODEL_ID,
            "prompt": PROMPT
        }

        with open(output_file, "a") as f:
            f.write(json.dumps(result) + "\n")
            f.flush()

        if index % 20 == 0 or index == len(remaining):
            print(
                f"{condition}: {index}/{len(remaining)} "
                f"| Latest answer: {answer[:70]}"
            )

    print(f"{condition.upper()} predictions saved.")

print("\nALL ROBUSTNESS EXPERIMENTS COMPLETED!")
