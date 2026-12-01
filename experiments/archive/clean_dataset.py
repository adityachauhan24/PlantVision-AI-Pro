
import csv
from pathlib import Path

from src.classifier_dataset import load_split, CLASSES

REPORT_DIR = Path("reports")
DUPLICATE_REPORT = REPORT_DIR / "duplicate_images.csv"

# Collect duplicate filenames to exclude
excluded = set()

with DUPLICATE_REPORT.open(
    "r", encoding="utf-8", newline=""
) as file:

    reader = csv.DictReader(file)

    for row in reader:
        if row["conflicting_labels"] == "True":
            excluded.add(
                (row["split"], row["filename"])
            )

# Create clean classification manifest
manifest_path = REPORT_DIR / "clean_classifier_manifest.csv"

with manifest_path.open(
    "w", encoding="utf-8", newline=""
) as file:

    writer = csv.writer(file)
    writer.writerow([
        "split", "image_path", "label_id", "class_name"
    ])

    for split in ["train", "val", "test"]:
        paths, labels = load_split(split)

        original_count = len(paths)
        clean_count = 0

        for path, label in zip(paths, labels):
            filename = Path(path).name

            if (split, filename) in excluded:
                continue

            writer.writerow([
                split,
                path,
                label,
                CLASSES[label]
            ])

            clean_count += 1

        print(f"\n{split.upper()}")
        print("Original:", original_count)
        print("Clean:", clean_count)
        print("Excluded:", original_count - clean_count)

print("\nTotal excluded:", len(excluded))
print("Saved:", manifest_path)
