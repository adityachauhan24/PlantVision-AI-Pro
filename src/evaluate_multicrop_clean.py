
import csv
import json
from pathlib import Path, PureWindowsPath

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models/plantvillage_multicrop_clean_finetuned.keras"
MANIFEST = ROOT / "reports/multicrop_clean_manifest.csv"
CLASSES_PATH = ROOT / "reports/multicrop_clean_classes.json"
REPORT_PATH = ROOT / "reports/multicrop_clean_test_results.json"
CONFUSION_PATH = ROOT / "reports/multicrop_clean_confusion_matrix.csv"

IMAGE_SIZE = 224
BATCH_SIZE = 16

# Convert Windows paths to WSL paths
def resolve_path(value):
    p = PureWindowsPath(value)

    if p.drive:
        return str(
            Path("/mnt", p.drive[0].lower(), *p.parts[1:])
        )

    return str(Path(value).resolve())


print("Loading class labels...", flush=True)

with open(CLASSES_PATH, encoding="utf-8") as f:
    classes = json.load(f)

class_to_index = {
    name: i for i, name in enumerate(classes)
}

print("Total classes:", len(classes), flush=True)

# Read only the reserved test split
with open(MANIFEST, newline="", encoding="utf-8") as f:
    rows = [
        row for row in csv.DictReader(f)
        if row["split"] == "test"
    ]

paths = [resolve_path(row["image_path"]) for row in rows]
y_true = np.array(
    [class_to_index[row["label"]] for row in rows]
)

print("Test images:", len(paths), flush=True)

# Image preprocessing must match training
def preprocess(path):
    data = tf.io.read_file(path)

    image = tf.io.decode_image(
        data,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])
    image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

    # EfficientNetB0: 0-255 RGB input
    return tf.cast(image, tf.float32)


dataset = tf.data.Dataset.from_tensor_slices(paths)
dataset = dataset.map(
    preprocess,
    num_parallel_calls=4
)
dataset = dataset.batch(BATCH_SIZE).prefetch(2)

print("Loading fine-tuned model...", flush=True)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

if model.output_shape[-1] != len(classes):
    raise ValueError("Model output classes do not match labels")

print("\nStarting test evaluation...\n", flush=True)

# No shuffling: predictions stay aligned with true labels
probabilities = model.predict(
    dataset,
    verbose=1
)

y_pred = np.argmax(probabilities, axis=1)

accuracy = accuracy_score(y_true, y_pred)
macro_precision = precision_score(
    y_true, y_pred, average="macro", zero_division=0
)
macro_recall = recall_score(
    y_true, y_pred, average="macro", zero_division=0
)
macro_f1 = f1_score(
    y_true, y_pred, average="macro", zero_division=0
)

print("\n========== FINAL TEST RESULTS ==========")
print(f"Test Accuracy:  {accuracy * 100:.2f}%")
print(f"Macro Precision: {macro_precision:.4f}")
print(f"Macro Recall:    {macro_recall:.4f}")
print(f"Macro F1:        {macro_f1:.4f}")

print("\nClassification report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0
    )
)

results = {
    "model": MODEL_PATH.name,
    "classes": len(classes),
    "test_images": len(y_true),
    "test_accuracy": float(accuracy),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1": float(macro_f1),
    "per_class": classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0
    ),
    "near_duplicate_leakage_audit": "pending"
}

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

cm = confusion_matrix(
    y_true, y_pred,
    labels=list(range(len(classes)))
)

with open(CONFUSION_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Actual / Predicted"] + classes)

    for name, row in zip(classes, cm):
        writer.writerow([name] + row.tolist())

print("\nSaved:", REPORT_PATH)
print("Saved:", CONFUSION_PATH)
print("Evaluation completed!")
