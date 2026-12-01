
from pathlib import Path
from collections import Counter

from src.config import DATA_DIR
from src.labels import get_class_name
ROOT = DATA_DIR / "plantseg" / "images"

CLASSES = [
    "tomato_bacterial_leaf_spot",
    "tomato_early_blight",
    "tomato_late_blight",
    "tomato_leaf_mold",
    "tomato_septoria_leaf_spot",
]

CLASS_TO_ID = {
    name: i for i, name in enumerate(CLASSES)
}

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_split(split):
    paths = []
    labels = []

    folder = ROOT / split

    for file in sorted(folder.iterdir()):
        if file.suffix.lower() not in EXTENSIONS:
            continue

        disease = get_class_name(file.name)

        if disease in CLASS_TO_ID:
            paths.append(str(file))
            labels.append(CLASS_TO_ID[disease])

    return paths, labels


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        paths, labels = load_split(split)
        counts = Counter(labels)

        print(f"\n{split.upper()} — {len(paths)} images")

        for name, class_id in CLASS_TO_ID.items():
            print(name, counts[class_id])
