
import tensorflow as tf

from src.config import SEED
from src.segmentation_dataset import (
    load_split,
    augment
)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 2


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


def create_dataset(split, training=False):

    images, masks = load_split(split)

    if not images:
        raise ValueError(f"No images in {split}")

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
        images, _ = load_split(split)
        print(split.upper(), len(images))

    for images, masks in create_dataset(
        "train", training=True
    ).take(1):

        print("Image shape:", images.shape)
        print("Mask shape:", masks.shape)
