
from pathlib import Path
from hashlib import sha256
from collections import defaultdict

from src.config import DATA_DIR

ROOT = DATA_DIR / "plantseg"
EXTENSIONS = {".jpg", ".jpeg", ".png"}

image_hashes = defaultdict(list)
mask_hashes = defaultdict(set)

for split in ["train", "val", "test"]:
    image_dir = ROOT / "images" / split
    mask_dir = ROOT / "annotations" / split

    count = 0

    for image_path in image_dir.iterdir():
        if image_path.suffix.lower() not in EXTENSIONS:
            continue

        mask_path = mask_dir / (image_path.stem + ".png")

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        image_hash = sha256(image_path.read_bytes()).hexdigest()
        mask_hash = sha256(mask_path.read_bytes()).hexdigest()

        image_hashes[image_hash].append(
            (split, image_path.name)
        )
        mask_hashes[image_hash].add(mask_hash)

        count += 1

    print(f"{split.upper()}: {count} pairs")

duplicates = [
    records
    for records in image_hashes.values()
    if len({split for split, _ in records}) > 1
]

conflicting_masks = sum(
    len(mask_set) > 1
    for mask_set in mask_hashes.values()
)

print("\nCross-split duplicate image groups:", len(duplicates))
print("Identical images with different mask files:",
      conflicting_masks)

for group in duplicates[:15]:
    print(group)
