
import csv
import hashlib
from pathlib import Path
from collections import defaultdict, Counter

from src.config import DATA_DIR

ROOT = DATA_DIR / "plantseg"
OUTPUT = DATA_DIR / "plantseg_clean_manifest.csv"
REPORT = Path("reports/segmentation_conflicts.csv")

EXTENSIONS = {".jpg", ".jpeg", ".png"}
PRIORITY = {"test": 0, "val": 1, "train": 2}


def file_hash(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


groups = defaultdict(list)

# Find all image-mask pairs
for split in ["train", "val", "test"]:

    image_dir = ROOT / "images" / split
    mask_dir = ROOT / "annotations" / split

    for image_path in sorted(image_dir.iterdir()):

        if image_path.suffix.lower() not in EXTENSIONS:
            continue

        mask_path = mask_dir / (image_path.stem + ".png")

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        image_hash = file_hash(image_path)
        mask_hash = file_hash(mask_path)

        groups[image_hash].append({
            "split": split,
            "image_path": str(image_path.resolve()),
            "mask_path": str(mask_path.resolve()),
            "mask_hash": mask_hash
        })


clean_records = []
conflicts = []
removed_duplicates = 0
conflicting_groups = 0

for image_hash, records in groups.items():

    unique_masks = {r["mask_hash"] for r in records}

    # Identical image, different annotations
    if len(unique_masks) > 1:
        conflicting_groups += 1
        for record in records:
            conflicts.append({
                "image_hash": image_hash,
                **record
            })
        continue

    # Identical image and identical mask:
    # retain only one copy
    records.sort(key=lambda r: PRIORITY[r["split"]])

    clean_records.append(records[0])
    removed_duplicates += len(records) - 1


# Save clean manifest
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)

    writer.writerow(["split", "image_path", "mask_path"])

    for record in clean_records:
        writer.writerow([
            record["split"],
            record["image_path"],
            record["mask_path"]
        ])


# Save excluded conflicting records for review
REPORT.parent.mkdir(parents=True, exist_ok=True)

with REPORT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image_hash",
            "split",
            "image_path",
            "mask_path",
            "mask_hash"
        ]
    )
    writer.writeheader()
    writer.writerows(conflicts)


counts = Counter(r["split"] for r in clean_records)

print("\nCLEAN SEGMENTATION DATASET")
print("Train:", counts["train"])
print("Val:", counts["val"])
print("Test:", counts["test"])

print("\nTotal retained pairs:", len(clean_records))
print("Conflicting mask groups:", conflicting_groups)
print("Records excluded for mask conflicts:", len(conflicts))
print("Duplicate copies removed:", removed_duplicates)

print("\nClean manifest:", OUTPUT)
print("Conflict report:", REPORT)
