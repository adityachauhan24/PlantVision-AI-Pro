
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

from src.config import DATA_DIR


# Dataset folder paths
ROOT = DATA_DIR / "plantseg"

IMAGE_DIR = ROOT / "images"
MASK_DIR = ROOT / "annotations"

EXTENSIONS = {".jpg", ".jpeg", ".png"}


# Check all three splits
for split in ["train", "val", "test"]:

    image_folder = IMAGE_DIR / split
    mask_folder = MASK_DIR / split

    images = sorted(
        f for f in image_folder.iterdir()
        if f.suffix.lower() in EXTENSIONS
    )

    masks = sorted(
        f for f in mask_folder.iterdir()
        if f.suffix.lower() in EXTENSIONS
    )

    image_names = {f.stem for f in images}
    mask_names = {f.stem for f in masks}

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Masks:", len(masks))
    print("Missing masks:", len(image_names - mask_names))
    print("Missing images:", len(mask_names - image_names))


# Display one matching image-mask pair
train_images = sorted(
    f for f in (IMAGE_DIR / "train").iterdir()
    if f.suffix.lower() in EXTENSIONS
)

image_path = train_images[0]
mask_path = MASK_DIR / "train" / (image_path.stem + ".png")

image = Image.open(image_path).convert("RGB")
mask = Image.open(mask_path)

print("\nSample image:", image_path.name)
print("Image size:", image.size)
print("Mask size:", mask.size)
print("Mask mode:", mask.mode)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original Leaf Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(mask, cmap="gray")
plt.title("Disease Annotation Mask")
plt.axis("off")

plt.tight_layout()
# plt.show()





import numpy as np

mask_array = np.array(mask)

print("Unique mask values:", np.unique(mask_array))
print("Disease pixels:", np.count_nonzero(mask_array))
print("Total pixels:", mask_array.size)






from collections import Counter
import re


def get_class_name(filename):
    name = Path(filename).stem

    # Remove numbers at the end
    name = re.sub(r"\s*\(\d+\)$", "", name)
    name = re.sub(r"_\d+$", "", name)

    # Remove image source
    name = re.split(
        r"_(?:Baidu|Bing|Google)(?:_|$)",
        name,
        flags=re.IGNORECASE
    )[0]

    # Fix duplicate disease names
    if name.startswith(
        "wheat_bacterial_leaf_streak_(black_chaff)"
    ):
        return "wheat_bacterial_leaf_streak_(black_chaff)"

    if name.startswith("wheat_septoria_blotch"):
        return "wheat_septoria_blotch"

    if name.startswith("banana_black_leaf_streak"):
        return "banana_black_leaf_streak"

    return name

train_folder = IMAGE_DIR / "train"
class_counts = Counter()

for file in train_folder.iterdir():
    if file.suffix.lower() not in EXTENSIONS:
        continue

    disease = get_class_name(file.name)
    class_counts[disease] += 1

print("\nTotal detected labels:", len(class_counts))

for disease, count in sorted(class_counts.items()):
    print(f"{disease}: {count}")





# Count classes in all dataset splits
split_counts = {}

for split in ["train", "val", "test"]:
    folder = IMAGE_DIR / split
    counts = Counter()

    for file in folder.iterdir():
        if file.suffix.lower() in EXTENSIONS:
            disease = get_class_name(file.name)
            counts[disease] += 1

    split_counts[split] = counts


# Initial eligibility criteria
# At least 50 train, 5 val and 5 test images
eligible_classes = []

for disease in sorted(split_counts["train"]):
    train_count = split_counts["train"][disease]
    val_count = split_counts["val"][disease]
    test_count = split_counts["test"][disease]

    if train_count >= 50 and val_count >= 5 and test_count >= 5:
        eligible_classes.append(disease)


print("\nELIGIBLE CLASSES:", len(eligible_classes))

for disease in eligible_classes:
    print(
        disease,
        "| Train:", split_counts["train"][disease],
        "| Val:", split_counts["val"][disease],
        "| Test:", split_counts["test"][disease]
    )
