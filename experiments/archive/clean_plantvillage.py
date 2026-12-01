
import csv
import hashlib
from pathlib import Path
from collections import defaultdict, Counter

from src.config import DATA_DIR

ROOT = DATA_DIR / "plantvillage_tomato"
INPUT = ROOT / "manifest.csv"
OUTPUT = ROOT / "clean_manifest.csv"

with INPUT.open("r", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

# Group identical files by SHA-256
groups = defaultdict(list)

for row in rows:
    path = Path(row["image_path"])
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    groups[file_hash].append(row)

# Preserve held-out splits over train
priority = {"test": 0, "val": 1, "train": 2}

excluded = set()

for records in groups.values():
    if len(records) <= 1:
        continue

    records = sorted(
        records,
        key=lambda r: priority[r["split"]]
    )

    # Keep one copy
    for duplicate in records[1:]:
        excluded.add(duplicate["image_path"])

clean_rows = [
    row for row in rows
    if row["image_path"] not in excluded
]

with OUTPUT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(clean_rows)

counts = Counter(row["split"] for row in clean_rows)

print("\nCLEAN PLANTVILLAGE DATASET")
print("Train:", counts["train"])
print("Val:", counts["val"])
print("Test:", counts["test"])
print("Total:", len(clean_rows))
print("Removed duplicates:", len(excluded))
print("Saved:", OUTPUT)
