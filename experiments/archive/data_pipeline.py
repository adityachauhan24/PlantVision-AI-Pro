
import csv
from pathlib import Path

import tensorflow as tf

from src.config import IMAGE_SIZE, BATCH_SIZE, SEED
from src.classifier_dataset import load_split

MANIFEST = Path("reports/final_classifier_manifest.csv")


def preprocess_image(path, label, efficientnet=False):

    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32)

    # Custom CNN: 0-1
    # EfficientNetB0: 0-255
    if not efficientnet:
        image = image / 255.0

    return image, label


def load_clean_split(split):

    paths = []
    labels = []

    with MANIFEST.open(
        "r", encoding="utf-8", newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            if row["split"] == split:
                paths.append(row["image_path"])
                labels.append(int(row["label_id"]))

    return paths, labels


def create_dataset(
    split,
    training=False,
    efficientnet=False,
    use_clean=True
):

    if use_clean:
        paths, labels = load_clean_split(split)
    else:
        paths, labels = load_split(split)

    if not paths:
        raise ValueError(f"No images found for {split}")

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=SEED
        )

    dataset = dataset.map(
        lambda path, label: preprocess_image(
            path, label, efficientnet
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


if __name__ == "__main__":

    for split in ["train", "val", "test"]:
        paths, labels = load_clean_split(split)

        print(f"{split.upper()}: {len(paths)} images")

    train_ds = create_dataset(
        "train",
        training=True,
        efficientnet=True
    )

    for images, labels in train_ds.take(1):

        print("\nImage batch:", images.shape)
        print("Label batch:", labels.shape)
        print(
            "Pixel range:",
            tf.reduce_min(images).numpy(),
            tf.reduce_max(images).numpy()
        )
