
import csv
import json
import random
from pathlib import Path, PureWindowsPath
from collections import Counter

import numpy as np
import tensorflow as tf

# ---------------- CONFIG ----------------

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 12

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "reports/multicrop_clean_manifest.csv"
MODEL_PATH = ROOT / "models/plantvillage_multicrop_clean_stage1.keras"
LABELS_PATH = ROOT / "reports/multicrop_clean_classes.json"
HISTORY_PATH = ROOT / "reports/multicrop_clean_training_history.csv"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
print("Available GPUs:", gpus, flush=True)

if not gpus:
    raise RuntimeError("GPU not detected. Training stopped.")

for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

# ---------------- LOAD DATA ----------------

def resolve_path(value):
    path = PureWindowsPath(value)
    if path.drive:
        return str(
            Path("/mnt", path.drive[0].lower(), *path.parts[1:])
        )
    return str(Path(value).resolve())


with open(MANIFEST, newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

classes = sorted(set(row["label"] for row in rows))
class_to_index = {
    name: index for index, name in enumerate(classes)
}

NUM_CLASSES = len(classes)

assert NUM_CLASSES == 39, f"Expected 39 classes, got {NUM_CLASSES}"

with open(LABELS_PATH, "w", encoding="utf-8") as file:
    json.dump(classes, file, indent=2)

def get_split(name):
    subset = [row for row in rows if row["split"] == name]

    paths = [resolve_path(row["image_path"]) for row in subset]
    labels = [class_to_index[row["label"]] for row in subset]

    return paths, labels

train_paths, train_labels = get_split("train")
val_paths, val_labels = get_split("val")
test_paths, test_labels = get_split("test")

print("\nDataset summary:", flush=True)
print("Classes:", NUM_CLASSES, flush=True)
print("Training:", len(train_paths), flush=True)
print("Validation:", len(val_paths), flush=True)
print("Test:", len(test_paths), flush=True)

# Check files before starting training
# Check a few paths instead of all 55,425
sample_paths = (
    train_paths[:5]
    + val_paths[:5]
    + test_paths[:5]
)

for path in sample_paths:
    if not Path(path).is_file():
        raise FileNotFoundError(path)

print("Sample image paths verified!", flush=True)

# ---------------- TF.DATA ----------------

def preprocess(path, label):
    image_bytes = tf.io.read_file(path)

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        [IMAGE_SIZE, IMAGE_SIZE]
    )

    # EfficientNetB0 expects 0-255 RGB inputs
    image = tf.cast(image, tf.float32)

    return image, label


def create_dataset(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        ds = ds.shuffle(
            buffer_size=min(len(paths), 5000),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    ds = ds.map(
        preprocess,
        num_parallel_calls=4
    )

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(2)

    return ds


train_ds = create_dataset(
    train_paths, train_labels, training=True
)
val_ds = create_dataset(val_paths, val_labels)

# ---------------- MODEL ----------------

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.10),
    tf.keras.layers.RandomZoom(0.10),
], name="augmentation")

base_model = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
)

base_model.trainable = False

inputs = tf.keras.Input(
    shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
)

x = augmentation(inputs)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.30)(x)

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ---------------- TRAIN ----------------

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=4,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.CSVLogger(
        HISTORY_PATH
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
]

print("\nStarting 39-class GPU training...\n", flush=True)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

print("\nStage 1 training completed!")
print("Saved model:", MODEL_PATH)
print("Saved labels:", LABELS_PATH)
print("Saved history:", HISTORY_PATH)
print("Test set reserved for final evaluation.")
