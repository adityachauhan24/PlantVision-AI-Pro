
import csv
from pathlib import Path

REPORT_DIR = Path("reports")

INPUT = REPORT_DIR / "clean_classifier_manifest.csv"
NEAR_DUP = REPORT_DIR / "near_duplicates.csv"
OUTPUT = REPORT_DIR / "final_classifier_manifest.csv"

# Prefer keeping images in the training split
priority = {"train": 0, "val": 1, "test": 2}

excluded = set()

with NEAR_DUP.open("r", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        split1 = row["split_1"]
        split2 = row["split_2"]

        if priority[split1] < priority[split2]:
            excluded.add((split2, row["image_2"]))
        else:
            excluded.add((split1, row["image_1"]))

counts = {"train": 0, "val": 0, "test": 0}
removed = {"train": 0, "val": 0, "test": 0}

with INPUT.open("r", newline="", encoding="utf-8") as src:
    with OUTPUT.open("w", newline="", encoding="utf-8") as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()

        for row in reader:
            split = row["split"]
            filename = Path(row["image_path"]).name

            if (split, filename) in excluded:
                removed[split] += 1
                continue

            writer.writerow(row)
            counts[split] += 1

print("\nFINAL CLASSIFIER DATASET")

for split in ["train", "val", "test"]:
    print(
        f"{split.upper()}: {counts[split]} images "
        f"(removed {removed[split]})"
    )

print("\nTotal:", sum(counts.values()))
print("Saved:", OUTPUT)

