
import json
import random
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# File locations
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

questions_file = DATA_DIR / "questions/v2_OpenEnded_mscoco_val2014_questions.json"
images_dir = DATA_DIR / "images"
images_dir.mkdir(parents=True, exist_ok=True)

# Load VQA questions
print("Loading VQA questions...")

with open(questions_file, "r") as f:
    data = json.load(f)

questions = data["questions"]

# Randomly select 400 questions reproducibly
random.seed(42)
selected = random.sample(questions, 400)

# Find unique image IDs
image_ids = sorted(set(q["image_id"] for q in selected))

print(f"Selected {len(selected)} questions.")
print(f"Need to download {len(image_ids)} unique images.")

# Download individual COCO images
def download_image(image_id):
    filename = f"COCO_val2014_{image_id:012d}.jpg"
    destination = images_dir / filename

    if destination.exists():
        return f"Already exists: {filename}"

    url = f"http://images.cocodataset.org/val2014/COCO_val2014_{image_id:012d}.jpg"
    try:
        urllib.request.urlretrieve(url, destination)
        return f"Downloaded: {filename}"
    except Exception as e:
        return f"FAILED: {filename} - {e}"

print("\nDownloading images...")

with ThreadPoolExecutor(max_workers=8) as executor:
    futures = [executor.submit(download_image, image_id) for image_id in image_ids]

    for i, future in enumerate(as_completed(futures), 1):
        print(f"[{i}/{len(image_ids)}] {future.result()}")

# Save selected questions
output_file = DATA_DIR / "selected_questions.json"

with open(output_file, "w") as f:
    json.dump(selected, f, indent=2)

print("\nDownload process finished!")
print(f"Selected questions saved to: {output_file}")
