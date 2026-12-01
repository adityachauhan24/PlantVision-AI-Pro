
import csv
from itertools import combinations
from pathlib import Path
from PIL import Image, ImageOps

MANIFEST = Path("reports/clean_classifier_manifest.csv")
OUTPUT = Path("reports/near_duplicates.csv")

# Smaller distance = more visually similar
THRESHOLD = 5


def image_hash(path):
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("L")
        img = img.resize((9, 8))

        pixels = list(img.get_flattened_data())

        bits = 0

        for row in range(8):
            for col in range(8):
                left = pixels[row * 9 + col]
                right = pixels[row * 9 + col + 1]

                bits = (bits << 1) | int(left > right)

        return bits


records = []

with MANIFEST.open(
    "r", encoding="utf-8", newline=""
) as file:

    reader = csv.DictReader(file)

    for row in reader:
        records.append({
            "split": row["split"],
            "class_name": row["class_name"],
            "path": row["image_path"],
            "hash": image_hash(row["image_path"])
        })


print("Total images checked:", len(records))

matches = []

for a, b in combinations(records, 2):

    # Focus on duplicates across dataset splits
    if a["split"] == b["split"]:
        continue

    distance = (a["hash"] ^ b["hash"]).bit_count()

    if distance <= THRESHOLD:
        matches.append([
            a["split"],
            Path(a["path"]).name,
            a["class_name"],
            b["split"],
            Path(b["path"]).name,
            b["class_name"],
            distance
        ])


OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open(
    "w", encoding="utf-8", newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "split_1",
        "image_1",
        "class_1",
        "split_2",
        "image_2",
        "class_2",
        "hash_distance"
    ])

    writer.writerows(matches)


print("Potential cross-split near-duplicates:", len(matches))
print("Report saved:", OUTPUT)

for match in matches[:20]:
    print(match)

