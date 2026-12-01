
import csv
import json
from pathlib import Path, PureWindowsPath

import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent

MODEL_IN = ROOT / "models/plantvillage_multicrop_clean_stage1.keras"
MODEL_OUT = ROOT / "models/plantvillage_multicrop_clean_finetuned.keras"
MANIFEST = ROOT / "reports/multicrop_clean_manifest.csv"
LABELS = ROOT / "reports/multicrop_clean_classes.json"
HISTORY = ROOT / "reports/multicrop_clean_finetune_history.csv"

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 8
SEED = 42

tf.keras.utils.set_random_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
print("Available GPUs:", gpus, flush=True)

if not gpus:
    raise RuntimeError("GPU not detected")

for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

# Read existing classes
with open(LABELS, encoding="utf-8") as f:
    classes = json.load(f)

class_to_index = {
    name: i for i, name in enumerate(classes)
}

# Convert Windows paths for WSL
def resolve_path(value):
    p = PureWindowsPath(value)

    if p.drive:
        return str(Path(
            "/mnt",
            p.drive[0].lower(),
            *p.parts[1:]
        ))

    return str(Path(value).resolve())


with open(MANIFEST, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))


def load_split(name):
    selected = [
        row for row in rows
        if row["split"] == name
    ]

    paths = [
        resolve_path(row["image_path"])
        for row in selected
    ]

    labels = [
        class_to_index[row["label"]]
        for row in selected
    ]

    return paths, labels


def preprocess(path, label):
    data = tf.io.read_file(path)

    image = tf.io.decode_image(
        data,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    # EfficientNet expects 0-255 inputs
    image = tf.cast(image, tf.float32)

    return image, label


def make_dataset(split, training=False):
    paths, labels = load_split(split)

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        ds = ds.shuffle(
            min(len(paths), 5000),
            seed=SEED
        )

    ds = ds.map(
        preprocess,
        num_parallel_calls=4
    )

    ds = ds.batch(BATCH_SIZE).prefetch(2)

    print(
        f"{split}: {len(paths)} images",
        flush=True
    )

    return ds


train_ds = make_dataset("train", True)
val_ds = make_dataset("val")

# Load Stage 1 best checkpoint
print("Loading Stage 1 model...", flush=True)

model = tf.keras.models.load_model(
    MODEL_IN,
    compile=False
)

# Find EfficientNet backbone
base_model = next(
    (
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
        and "efficientnet" in layer.name.lower()
    ),
    None
)

if base_model is None:
    raise RuntimeError(
        "EfficientNet backbone not found"
    )

# Unfreeze only the last 25 layers
base_model.trainable = True

for layer in base_model.layers:
    layer.trainable = False

for layer in base_model.layers[-25:]:
    if not isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = True

trainable_count = sum(
    int(layer.trainable)
    for layer in base_model.layers
)

print(
    "Trainable backbone layers:",
    trainable_count,
    flush=True
)

# Very low learning rate for fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_OUT,
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    ),

    tf.keras.callbacks.CSVLogger(HISTORY)
]

print(
    "\nStarting Stage 2 fine-tuning...\n",
    flush=True
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

print("\nFine-tuning completed!", flush=True)
print("Best checkpoint:", MODEL_OUT, flush=True)
print("History:", HISTORY, flush=True)
print("Test dataset remains unused.")
