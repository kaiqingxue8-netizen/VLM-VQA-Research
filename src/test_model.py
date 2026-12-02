
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"

print("Loading processor...")
processor = AutoProcessor.from_pretrained(MODEL_ID)

print("Loading model...")
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32
).to("mps")

model.eval()

print("Model loaded successfully!")

# Load one example from your prepared dataset
import json
from pathlib import Path

base_dir = Path(__file__).resolve().parent.parent

with open(base_dir / "data/prepared_dataset.json", "r") as f:
    dataset = json.load(f)

example = dataset[0]

image = Image.open(example["image"]).convert("RGB")
question = example["question"]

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
).to("mps")

print("Generating answer...")

with torch.no_grad():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=False
    )

generated_tokens = generated_ids[:, inputs["input_ids"].shape[1]:]

answer = processor.batch_decode(
    generated_tokens,
    skip_special_tokens=True
)[0].strip()

print("\nQuestion:", question)
print("Model output:", answer)
print("Reference answers:", example["answers"])

