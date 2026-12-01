
import csv
import hashlib
from pathlib import Path
from collections import defaultdict, Counter

from src.config import DATA_DIR

manifest = DATA_DIR / "plantvillage_tomato" / "manifest.csv"

hashes = defaultdict(list)
leaf_groups = defaultdict(set)
counts = Counter()

with manifest.open("r", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    split = row["split"]
    label = row["class_name"]
    path = Path(row["image_path"])
    leaf_id = row["leaf_id"]

    if not path.exists():
        raise FileNotFoundError(path)

    counts[(split, label)] += 1

    image_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    hashes[image_hash].append((split, label, path.name))

    # Leaf identifier is checked within each disease
    leaf_groups[(label, leaf_id)].add(split)

cross_split_duplicates = [
    records for records in hashes.values()
    if len({r[0] for r in records}) > 1
]

cross_split_leaves = [
    key for key, splits in leaf_groups.items()
    if len(splits) > 1
]

print("\nPLANTVILLAGE DATASET AUDIT")

for split in ["train", "val", "test"]:
    print(
        f"{split.upper()}:",
        sum(v for (s, _), v in counts.items() if s == split)
    )

print("\nExact cross-split duplicate groups:",
      len(cross_split_duplicates))

print("Leaf IDs across multiple splits:",
      len(cross_split_leaves))

for records in cross_split_duplicates[:10]:
    print("Duplicate:", records)

for key in cross_split_leaves[:10]:
    print("Repeated leaf ID:", key)

print("\nAudit completed.")
