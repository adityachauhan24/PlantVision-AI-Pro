
import csv
import tensorflow as tf
from pathlib import Path, PureWindowsPath
from src.config import DATA_DIR, SEED

MANIFEST = DATA_DIR / "plantseg_clean_manifest.csv"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 4



def resolve_path(raw_path):
    raw_path = raw_path.strip()

    # Already a Linux absolute path
    if raw_path.startswith("/"):
        return raw_path

    # Convert saved Windows paths to current project paths
    parts = PureWindowsPath(raw_path).parts

    for i, part in enumerate(parts):
        if part.lower() == "data":
            return str(
                DATA_DIR.parent / Path(*parts[i:])
            )

    # Handle relative paths
    return str(DATA_DIR.parent / Path(raw_path))


def load_split(split):
    images = []
    masks = []

    with MANIFEST.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if row["split"] == split:

                image_path = resolve_path(row["image_path"])
                mask_path = resolve_path(row["mask_path"])

                if not Path(image_path).is_file():
                    raise FileNotFoundError(image_path)

                if not Path(mask_path).is_file():
                    raise FileNotFoundError(mask_path)

                images.append(image_path)
                masks.append(mask_path)

    return images, masks


def preprocess(image_path, mask_path):
    image = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0

    mask = tf.io.read_file(mask_path)
    mask = tf.io.decode_png(mask, channels=1)

    mask = tf.image.resize(
        mask,
        IMAGE_SIZE,
        method="nearest"
    )

    mask = tf.cast(mask > 0, tf.float32)

    return image, mask


def augment(image, mask):
    # Horizontal flip
    if tf.random.uniform([]) > 0.5:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)

    # Vertical flip
    if tf.random.uniform([]) > 0.5:
        image = tf.image.flip_up_down(image)
        mask = tf.image.flip_up_down(mask)

    # Rotate both by the same angle
    k = tf.random.uniform(
        [], minval=0, maxval=4, dtype=tf.int32
    )

    image = tf.image.rot90(image, k)
    mask = tf.image.rot90(mask, k)

    return image, mask


def create_dataset(split, training=False):

    images, masks = load_split(split)

    if not images:
        raise ValueError(f"No data found for {split}")

    ds = tf.data.Dataset.from_tensor_slices(
        (images, masks)
    )

    if training:
        ds = ds.shuffle(
            len(images),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    ds = ds.map(
        preprocess,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if training:
        ds = ds.map(
            augment,
            num_parallel_calls=tf.data.AUTOTUNE
        )

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        images, masks = load_split(split)
        print(f"{split.upper()}: {len(images)} pairs")

    for images, masks in create_dataset(
        "train", training=True
    ).take(1):

        print("Image shape:", images.shape)
        print("Mask shape:", masks.shape)
        print(
            "Mask values:",
            tf.unique(
                tf.reshape(masks, [-1])
            )[0].numpy()
        )
