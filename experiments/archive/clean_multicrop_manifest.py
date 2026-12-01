
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

OLD_MANIFEST = REPORTS / "multicrop_manifest.csv"
DUPLICATE_REPORT = REPORTS / "multicrop_near_duplicates.csv"
CLEAN_MANIFEST = REPORTS / "multicrop_clean_manifest.csv"
EXCLUDED_REPORT = REPORTS / "multicrop_excluded_images.csv"


def normalize_path(path):
    return str(path).replace("\\", "/").casefold()


# Step 1: Read original dataset manifest
with open(OLD_MANIFEST, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

print("Original images:", len(rows), flush=True)


# Step 2: Collect all flagged images
flagged = set()

with open(DUPLICATE_REPORT, newline="", encoding="utf-8") as f:
    pairs = list(csv.DictReader(f))

for pair in pairs:
    flagged.add(normalize_path(pair["image_1"]))
    flagged.add(normalize_path(pair["image_2"]))

print("Flagged near-duplicate pairs:", len(pairs), flush=True)
print("Unique flagged images:", len(flagged), flush=True)


# Step 3: Separate clean and excluded records
clean_rows = []
excluded_rows = []

for i, row in enumerate(rows, start=1):
    key = normalize_path(row["image_path"])

    if key in flagged:
        excluded_rows.append(row)
    else:
        clean_rows.append(row)

    if i % 5000 == 0 or i == len(rows):
        percentage = i / len(rows) * 100
        print(
            f"Processed {i:,}/{len(rows):,} "
            f"({percentage:.1f}%)",
            flush=True
        )


# Step 4: Safety checks
assert len(rows) == 55425, "Unexpected source dataset size"
assert len(pairs) == 76, "Duplicate report changed"
assert len(flagged) == 143, "Unexpected number of flagged images"
assert len(excluded_rows) == len(flagged), (
    "Some flagged paths were not found in manifest"
)
assert len(clean_rows) == 55282, "Unexpected clean dataset size"

original_classes = {row["label"] for row in rows}
clean_classes = {row["label"] for row in clean_rows}

assert original_classes == clean_classes, (
    "Cleanup removed an entire class"
)


# Step 5: Save new manifest
with open(CLEAN_MANIFEST, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=["image_path", "label", "split"]
    )
    writer.writeheader()
    writer.writerows(clean_rows)


# Step 6: Save exclusion report
with open(EXCLUDED_REPORT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=["image_path", "label", "split"]
    )
    writer.writeheader()
    writer.writerows(excluded_rows)


# Step 7: Summary
counts = Counter(row["split"] for row in clean_rows)

print("\n========== CLEANUP SUMMARY ==========")
print("Original images:", len(rows))
print("Excluded images:", len(excluded_rows))
print("Remaining images:", len(clean_rows))
print("Classes retained:", len(clean_classes))
print("Train:", counts["train"])
print("Validation:", counts["val"])
print("Test:", counts["test"])
print("Clean manifest:", CLEAN_MANIFEST)
print("Excluded report:", EXCLUDED_REPORT)
print("\nOriginal images and models unchanged!")
