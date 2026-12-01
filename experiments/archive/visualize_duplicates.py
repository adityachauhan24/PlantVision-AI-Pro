
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

REPORT_DIR = Path("reports")

INPUT_CSV = REPORT_DIR / "near_duplicates.csv"
OUTPUT = REPORT_DIR / "near_duplicate_comparison.png"

DATA_DIR = Path("data/plantseg/images")

pairs = []

with INPUT_CSV.open(
    "r", encoding="utf-8", newline=""
) as f:
    pairs = list(csv.DictReader(f))

if not pairs:
    print("No potential near-duplicates found.")
    raise SystemExit

fig, axes = plt.subplots(
    len(pairs), 2,
    figsize=(11, len(pairs) * 3)
)

if len(pairs) == 1:
    axes = [axes]

for i, pair in enumerate(pairs):

    path1 = DATA_DIR / pair["split_1"] / pair["image_1"]
    path2 = DATA_DIR / pair["split_2"] / pair["image_2"]

    with Image.open(path1) as img:
        axes[i][0].imshow(img.convert("RGB"))

    with Image.open(path2) as img:
        axes[i][1].imshow(img.convert("RGB"))

    axes[i][0].set_title(
        f'{pair["split_1"]}: {pair["class_1"]}',
        fontsize=10
    )

    axes[i][1].set_title(
        f'{pair["split_2"]}: {pair["class_2"]}\n'
        f'dHash distance: {pair["hash_distance"]}',
        fontsize=10
    )

    axes[i][0].axis("off")
    axes[i][1].axis("off")

plt.tight_layout()
plt.savefig(OUTPUT, dpi=150)
plt.show()

print("Saved:", OUTPUT)
