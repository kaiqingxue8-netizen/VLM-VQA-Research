import json
import time
import torch
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_FILE = BASE_DIR / "data/prepared_dataset.json"
OUTPUT_DIR = BASE_DIR / "results/prompting"

MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"

PROMPTS = {
    "direct": "Answer the question about the image.",
    "concise": (
        "Answer the question about the image "
        "using a short, concise answer."
    ),
    "structured": (
        "Examine the image carefully. Identify the visual evidence "
        "relevant to the question, then provide a direct answer. "
        "Do not include unsupported details."
    )
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

for strategy, instruction in PROMPTS.items():

    output_file = OUTPUT_DIR / f"{strategy}_predictions.jsonl"

    completed_ids = set()

    if output_file.exists():
        with open(output_file, "r") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    completed_ids.add(record["question_id"])

    remaining = [
        item for item in dataset
        if item["question_id"] not in completed_ids
    ]

    print("\n" + "=" * 50)
    print("PROMPT STRATEGY:", strategy.upper())
    print("Already completed:", len(completed_ids))
    print("Remaining:", len(remaining))
    print("=" * 50)

    for index, item in enumerate(remaining, start=1):

        image_path = BASE_DIR / item["image"]
        image = Image.open(image_path).convert("RGB")

        question = item["question"]

        prompt = (
            f"{instruction}\n"
            f"Question: {question}"
        )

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
            "image": item["image"],
            "question": question,
            "prediction": answer,
            "reference_answers": item["answers"],
            "multiple_choice_answer": item["multiple_choice_answer"],
            "inference_time_seconds": elapsed,
            "model": MODEL_ID,
            "prompt_strategy": strategy,
            "prompt_instruction": instruction
        }

        with open(output_file, "a") as f:
            f.write(json.dumps(result) + "\n")
            f.flush()

        if index % 20 == 0 or index == len(remaining):
            print(
                f"{strategy}: {index}/{len(remaining)} "
                f"| Latest answer: {answer[:70]}"
            )

    print(f"{strategy.upper()} predictions saved.")

print("\nALL PROMPT EXPERIMENTS COMPLETED!")
