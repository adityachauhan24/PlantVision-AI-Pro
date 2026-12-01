
from pathlib import Path
from collections import defaultdict
import hashlib
import csv

BASE = Path("data/plantvillage_tfds/downloads/extracted")

matches = list(
    BASE.rglob("Plant_leave_diseases_dataset_without_augmentation")
)

if not matches:
    raise FileNotFoundError("PlantVillage dataset not found")

dataset = matches[0]

extensions = {".jpg", ".jpeg", ".png"}

hashes = defaultdict(list)
total = 0

for folder in sorted(dataset.iterdir()):
    if not folder.is_dir():
        continue

    for image in folder.iterdir():
        if not image.is_file():
            continue
        if image.suffix.lower() not in extensions:
            continue

        digest = hashlib.sha256()

        with open(image, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)

        hashes[digest.hexdigest()].append(image)
        total += 1
        if total % 2000 == 0:
            print(f"Checked {total:,} images...", flush=True)

duplicate_groups = [
    paths for paths in hashes.values()
    if len(paths) > 1
]

conflicting_groups = [
    paths for paths in duplicate_groups
    if len({p.parent.name for p in paths}) > 1
]

print("Dataset:", dataset)
print("Total images:", total)
print("Unique image files:", len(hashes))
print("Duplicate groups:", len(duplicate_groups))
print("Extra duplicate copies:", total - len(hashes))
print("Conflicting-label groups:", len(conflicting_groups))

reports = Path("reports")
reports.mkdir(exist_ok=True)

with open(reports / "multicrop_duplicates.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["hash", "class", "image_path"])

    for digest, paths in hashes.items():
        if len(paths) > 1:
            for path in paths:
                writer.writerow([digest, path.parent.name, str(path)])

print("Report saved: reports/multicrop_duplicates.csv")
