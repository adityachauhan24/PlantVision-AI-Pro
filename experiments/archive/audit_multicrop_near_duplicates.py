
import csv
import time
from pathlib import Path, PureWindowsPath
from collections import defaultdict
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "reports/multicrop_manifest.csv"
HASH_REPORT = ROOT / "reports/multicrop_image_hashes.csv"
RESULT_REPORT = ROOT / "reports/multicrop_near_duplicates.csv"

THRESHOLD = 3
MAX_SAVED_PAIRS = 2000


def resolve_path(value):
    p = PureWindowsPath(value)

    if p.drive:
        return Path("/mnt", p.drive[0].lower(), *p.parts[1:])

    return Path(value)


def dhash(path):
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("L").resize((9, 8))

        pixels = list(img.getdata())

    value = 0

    for y in range(8):
        for x in range(8):
            left = pixels[y * 9 + x]
            right = pixels[y * 9 + x + 1]

            value = (value << 1) | int(left > right)

    return value


def chunks(value):
    return [
        (i, (value >> (16 * i)) & 0xFFFF)
        for i in range(4)
    ]


with MANIFEST.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

print("Total images:", len(rows), flush=True)

start = time.time()
records = []
failed = []

# Load cached hashes if available
cache = {}

if HASH_REPORT.exists():
    with HASH_REPORT.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cache[row["image_path"]] = int(row["hash"], 16)

print("Cached hashes:", len(cache), flush=True)

for i, row in enumerate(rows, start=1):
    path = resolve_path(row["image_path"])

    try:
        key = row["image_path"]

        if key in cache:
            value = cache[key]
        else:
            value = dhash(path)

        records.append({
            "path": key,
            "label": row["label"],
            "split": row["split"],
            "hash": value
        })

    except Exception as e:
        failed.append((str(path), str(e)))

    if i % 2000 == 0 or i == len(rows):
        percentage = i / len(rows) * 100

        print(
            f"Hashed {i:,}/{len(rows):,} "
            f"({percentage:.1f}%) | "
            f"Elapsed: {time.time() - start:.1f}s",
            flush=True
        )

if failed:
    print("Unreadable images:", len(failed), flush=True)
    for item in failed[:5]:
        print(item, flush=True)

    raise RuntimeError(
        "Audit incomplete: unreadable images found"
    )

# Save hashes for future reruns
with HASH_REPORT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "hash"])

    for rec in records:
        writer.writerow([
            rec["path"],
            f"{rec['hash']:016x}"
        ])

print("\nSearching across train/val/test splits...", flush=True)

buckets = defaultdict(list)
total_pairs = 0
saved_pairs = 0
affected_images = set()

with RESULT_REPORT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)

    writer.writerow([
        "image_1",
        "split_1",
        "label_1",
        "image_2",
        "split_2",
        "label_2",
        "hamming_distance"
    ])

    for i, rec in enumerate(records):

        candidates = set()

        for part in chunks(rec["hash"]):
            candidates.update(buckets[part])

        for j in candidates:
            other = records[j]

            if other["split"] == rec["split"]:
                continue

            distance = (
                rec["hash"] ^ other["hash"]
            ).bit_count()

            if distance <= THRESHOLD:
                total_pairs += 1

                affected_images.add(i)
                affected_images.add(j)

                if saved_pairs < MAX_SAVED_PAIRS:
                    writer.writerow([
                        other["path"],
                        other["split"],
                        other["label"],
                        rec["path"],
                        rec["split"],
                        rec["label"],
                        distance
                    ])

                    saved_pairs += 1

        for part in chunks(rec["hash"]):
            buckets[part].append(i)

        if (i + 1) % 5000 == 0:
            print(
                f"Compared {i+1:,}/{len(records):,} | "
                f"Candidate pairs found: {total_pairs:,}",
                flush=True
            )

print("\n========== AUDIT SUMMARY ==========")
print("Total images:", len(records))
print("Cross-split near-duplicate pairs:", total_pairs)
print("Images involved:", len(affected_images))
print("Pairs saved for review:", saved_pairs)
print("Total seconds:", round(time.time() - start, 1))
print("Report:", RESULT_REPORT)
print("Hash cache:", HASH_REPORT)

