
import csv
from pathlib import Path
import tensorflow as tf

from src.config import DATA_DIR, SEED

MANIFEST = DATA_DIR / "plantvillage_tomato" / "clean_manifest.csv"

CLASSES = [
    "tomato_bacterial_leaf_spot",
    "tomato_early_blight",
    "tomato_late_blight",
    "tomato_leaf_mold",
    "tomato_septoria_leaf_spot",
]

CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16


def get_split(split):
    paths, labels = [], []

    with MANIFEST.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == split:
                paths.append(row["image_path"])
                labels.append(CLASS_TO_ID[row["class_name"]])

    return paths, labels


def preprocess(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMAGE_SIZE)

    # EfficientNetB0 expects float RGB values from 0 to 255
    image = tf.cast(image, tf.float32)

    return image, label


def create_dataset(split, training=False):
    paths, labels = get_split(split)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        ds = ds.shuffle(len(paths), seed=SEED)

    ds = ds.map(
        preprocess,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        paths, labels = get_split(split)
        print(f"{split.upper()}: {len(paths)} images")

    for images, labels in create_dataset("train").take(1):
        print("Image batch:", images.shape)
        print("Label batch:", labels.shape)
        print("Pixel minimum:", tf.reduce_min(images).numpy())
        print("Pixel maximum:", tf.reduce_max(images).numpy())
