
from pathlib import Path
from collections import Counter
from datasets import load_dataset
from src.config import DATA_DIR
import csv
import hashlib

# 5 tomato diseases
CLASSES = {
    "Tomato___Bacterial_spot": "tomato_bacterial_leaf_spot",
    "Tomato___Early_blight": "tomato_early_blight",
    "Tomato___Late_blight": "tomato_late_blight",
    "Tomato___Leaf_Mold": "tomato_leaf_mold",
    "Tomato___Septoria_leaf_spot": "tomato_septoria_leaf_spot",
}

OUTPUT_DIR = DATA_DIR / "plantvillage_tomato"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading PlantVillage dataset...")

dataset = load_dataset(
    "geraldmc/plantvillage-full",
    revision="v0.1.0",
    split="train"
)

print("Dataset loaded:", len(dataset))

manifest = []
counts = Counter()

for i, row in enumerate(dataset):

    source_label = row["class_label"]

    if source_label not in CLASSES:
        continue

    disease = CLASSES[source_label]

    # Preserve original held-out test allocation
    original_split = row["split"]

    if original_split == "test":
        split = "test"
    else:
        # Deterministic validation split by leaf ID
        leaf_id = str(row["leaf_id"])
        key = f"{source_label}:{leaf_id}"
        h = hashlib.sha256(key.encode()).hexdigest()

        split = (
            "val" if int(h[:8], 16) % 100 < 15
            else "train"
        )

    folder = OUTPUT_DIR / split / disease
    folder.mkdir(parents=True, exist_ok=True)

    filename = f"{disease}_{i:06d}.jpg"
    path = folder / filename

    image = row["image"].convert("RGB")
    image.save(path, quality=95)

    manifest.append([
        split,
        str(path),
        disease,
        str(row["leaf_id"])
    ])

    counts[(split, disease)] += 1

# Save metadata
csv_path = OUTPUT_DIR / "manifest.csv"

with csv_path.open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.writer(f)
    writer.writerow([
        "split", "image_path", "class_name", "leaf_id"
    ])
    writer.writerows(manifest)

print("\nDOWNLOAD & EXTRACTION COMPLETED")
print("Total tomato images:", len(manifest))

for split in ["train", "val", "test"]:
    print(f"\n{split.upper()}")

    for disease in CLASSES.values():
        print(disease, counts[(split, disease)])

print("\nSaved manifest:", csv_path)
