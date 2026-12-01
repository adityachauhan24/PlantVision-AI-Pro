
from pathlib import Path
from collections import defaultdict
import csv
import random
import time

SEED = 42
random.seed(SEED)

ROOT = Path("data/plantvillage_tfds/downloads/extracted")
REPORTS = Path("reports")
EXTENSIONS = {".jpg", ".jpeg", ".png"}

start_time = time.time()

matches = list(
    ROOT.rglob("Plant_leave_diseases_dataset_without_augmentation")
)

if len(matches) != 1:
    raise RuntimeError(
        f"Expected one dataset folder, found {len(matches)}"
    )

dataset = matches[0]

# Read duplicate information
duplicate_hashes = {}

with open(
    REPORTS / "multicrop_duplicates.csv",
    newline="",
    encoding="utf-8"
) as f:
    for row in csv.DictReader(f):
        duplicate_hashes[
            str(Path(row["image_path"]).resolve())
        ] = row["hash"]

classes = sorted(
    folder for folder in dataset.iterdir()
    if folder.is_dir()
)

# Count total images
total_images = sum(
    1
    for folder in classes
    for path in folder.iterdir()
    if path.is_file() and path.suffix.lower() in EXTENSIONS
)

print(f"Total images found: {total_images:,}", flush=True)
print(f"Total classes: {len(classes)}", flush=True)
print("Starting dataset split...\n", flush=True)

rows = []
seen_hashes = set()
processed = 0

for class_number, folder in enumerate(classes, start=1):

    images = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    unique_images = []

    for path in images:
        key = str(path.resolve())
        digest = duplicate_hashes.get(key)

        if digest is not None:
            if digest in seen_hashes:
                processed += 1
                continue
            seen_hashes.add(digest)

        unique_images.append(path)
        processed += 1

        if processed % 2000 == 0:
            percent = processed / total_images * 100
            elapsed = time.time() - start_time

            print(
                f"Processed {processed:,}/{total_images:,} "
                f"images ({percent:.1f}%) | "
                f"Elapsed: {elapsed:.1f}s",
                flush=True
            )

    random.shuffle(unique_images)

    n = len(unique_images)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    for i, path in enumerate(unique_images):

        if i < n_train:
            split = "train"
        elif i < n_train + n_val:
            split = "val"
        else:
            split = "test"

        rows.append({
            "image_path": str(path.resolve()),
            "label": folder.name,
            "split": split
        })

    print(
        f"Class {class_number}/{len(classes)} completed: "
        f"{folder.name} ({n:,} unique images)",
        flush=True
    )

REPORTS.mkdir(exist_ok=True)

output = REPORTS / "multicrop_manifest.csv"

with open(output, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["image_path", "label", "split"]
    )
    writer.writeheader()
    writer.writerows(rows)

counts = defaultdict(int)

for row in rows:
    counts[row["split"]] += 1

elapsed = time.time() - start_time

print("\nDataset split completed!")
print("Classes:", len(classes))
print("Unique images:", len(rows))
print("Train:", counts["train"])
print("Validation:", counts["val"])
print("Test:", counts["test"])
print(f"Total time: {elapsed:.1f} seconds")
print("Saved:", output)
