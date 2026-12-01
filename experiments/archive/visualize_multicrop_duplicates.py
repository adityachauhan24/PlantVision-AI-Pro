
import csv
from pathlib import Path, PureWindowsPath
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports/multicrop_near_duplicates.csv"
OUTPUT = ROOT / "reports/multicrop_duplicate_review"

OUTPUT.mkdir(exist_ok=True)

def resolve_path(value):
    path = PureWindowsPath(value)

    if path.drive:
        return Path(
            "/mnt",
            path.drive[0].lower(),
            *path.parts[1:]
        )

    return Path(value)

with REPORT.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

PAIRS_PER_SHEET = 12
WIDTH = 880
ROW_HEIGHT = 205

for start in range(0, len(rows), PAIRS_PER_SHEET):
    batch = rows[start:start + PAIRS_PER_SHEET]

    sheet = Image.new(
        "RGB",
        (WIDTH, len(batch) * ROW_HEIGHT),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for j, row in enumerate(batch):
        y = j * ROW_HEIGHT

        for side in (1, 2):
            path = resolve_path(row[f"image_{side}"])

            with Image.open(path) as source:
                img = ImageOps.exif_transpose(source).convert("RGB")
                img.thumbnail((220, 165))

            x = 10 if side == 1 else 450
            sheet.paste(img, (x, y + 25))

            label = row[f"label_{side}"][:38]
            split = row[f"split_{side}"]

            draw.text(
                (x, y + 5),
                f"{split}: {label}",
                fill="black"
            )

        draw.text(
            (240, y + 90),
            f"#{start+j+1}\ndHash={row['hamming_distance']}",
            fill="black"
        )

        draw.line(
            [(0, y + ROW_HEIGHT - 2),
             (WIDTH, y + ROW_HEIGHT - 2)],
            fill="#bbbbbb",
            width=2
        )

    filename = OUTPUT / f"review_{start//PAIRS_PER_SHEET+1:02d}.jpg"
    sheet.save(filename, quality=90)

    print("Saved:", filename, flush=True)

print("Total pairs:", len(rows))
print("Sheets generated:", (len(rows) + PAIRS_PER_SHEET - 1)//PAIRS_PER_SHEET)
