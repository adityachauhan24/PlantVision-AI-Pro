
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from src.classifier_dataset import load_split, CLASSES


hashes = defaultdict(list)

for split in ["train", "val", "test"]:
    paths, labels = load_split(split)

    print(f"\n{split.upper()}: {len(paths)} images")

    for path, label in zip(paths, labels):
        image_hash = sha256(
            Path(path).read_bytes()
        ).hexdigest()

        hashes[image_hash].append(
            (split, CLASSES[label], Path(path).name)
        )


print("\nChecking exact duplicate images...")

duplicate_groups = 0
cross_split_groups = 0

for records in hashes.values():
    if len(records) > 1:
        duplicate_groups += 1

        splits = {record[0] for record in records}

        if len(splits) > 1:
            cross_split_groups += 1
            print("\nCross-split duplicate:", records)




import csv

report_path = Path("reports/duplicate_images.csv")
report_path.parent.mkdir(parents=True, exist_ok=True)

with report_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)

    writer.writerow([
        "hash",
        "split",
        "class_name",
        "filename",
        "cross_split",
        "conflicting_labels"
    ])

    for image_hash, records in hashes.items():
        if len(records) <= 1:
            continue

        splits = {r[0] for r in records}
        classes = {r[1] for r in records}

        cross_split = len(splits) > 1
        conflicting = len(classes) > 1

        for split, class_name, filename in records:
            writer.writerow([
                image_hash,
                split,
                class_name,
                filename,
                cross_split,
                conflicting
            ])

print("\nSaved report:", report_path)





print("\nDuplicate groups:", duplicate_groups)
print("Cross-split duplicate groups:", cross_split_groups)
