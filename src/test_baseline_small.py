
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_FILE = BASE_DIR / "data/prepared_dataset.json"
OUTPUT_FILE = BASE_DIR / "results/baseline/test_predictions.jsonl"
DEVICE = "mps"
MAX_NEW_TOKENS = 50

# --------------------------------------------------
# 2. Check hardware
# --------------------------------------------------

if not torch.backends.mps.is_available():
    raise RuntimeError("Apple MPS is not available.")

print("Device:", DEVICE)
print("Loading dataset...")

with open(DATASET_FILE, "r") as f:
    dataset = json.load(f)

dataset = dataset[:5]
print("Test examples:", len(dataset))

# --------------------------------------------------
# 3. Load existing predictions (for resuming)
# --------------------------------------------------

completed_ids = set()

if OUTPUT_FILE.exists():
    with open(OUTPUT_FILE, "r") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                completed_ids.add(record["question_id"])

print("Already completed:", len(completed_ids))
print("Remaining:", len(dataset) - len(completed_ids))

# --------------------------------------------------
# 4. Load model and processor
# --------------------------------------------------

print("\nLoading processor...")
processor = AutoProcessor.from_pretrained(MODEL_ID)

print("Loading model...")
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32
).to(DEVICE)

model.eval()

print("Model loaded successfully!")

# --------------------------------------------------
# 5. Run baseline inference
# --------------------------------------------------

total_start = time.perf_counter()
new_predictions = 0

with open(OUTPUT_FILE, "a") as output_file:

    for index, example in enumerate(dataset, start=1):

        question_id = example["question_id"]

        # Skip examples already completed
        if question_id in completed_ids:
            continue

        image_path = BASE_DIR / example["image"]
        question = example["question"]

        print(
            f"\nProcessing {index}/{len(dataset)} "
            f"| Question ID: {question_id}"
        )

        # Load image
        image = Image.open(image_path).convert("RGB")

        # Prepare model input
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question}
                ]
            }
        ]

        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(DEVICE)

        # Generate answer
        start_time = time.perf_counter()

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False
            )

        inference_time = time.perf_counter() - start_time

        # Extract generated answer only
        generated_tokens = generated_ids[
            :, inputs["input_ids"].shape[1]:
        ]

        prediction = processor.batch_decode(
            generated_tokens,
            skip_special_tokens=True
        )[0].strip()

        # Save prediction and reference answers
        record = {
            "question_id": question_id,
            "image_id": example["image_id"],
           "image": str(image_path),
            "question": question,
            "prediction": prediction,
            "reference_answers": example["answers"],
            "multiple_choice_answer": example[
                "multiple_choice_answer"
            ],
            "inference_time_seconds": round(inference_time, 4),
            "model": MODEL_ID,
            "status": "success"
        }

        output_file.write(json.dumps(record) + "\n")
        output_file.flush()

        new_predictions += 1
        completed_ids.add(question_id)

        print("Prediction:", prediction)
        print(f"Inference time: {inference_time:.2f} seconds")
        print(
            f"Progress: {len(completed_ids)}/{len(dataset)}"
        )

        image.close()

# --------------------------------------------------
# 6. Summary
# --------------------------------------------------

total_time = time.perf_counter() - total_start

print("\n" + "=" * 45)
print("BASELINE INFERENCE COMPLETED")
print("=" * 45)

print("Total dataset examples:", len(dataset))
print("New predictions generated:", new_predictions)
print("Total completed:", len(completed_ids))
print(f"Total runtime: {total_time / 60:.2f} minutes")
print("Output saved to:", OUTPUT_FILE)
