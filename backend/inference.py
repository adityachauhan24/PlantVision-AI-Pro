
import io
import json
import base64
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent.parent

CLASSIFIER_PATH = BASE_DIR / "models" / "plantvillage_multicrop_clean_finetuned.keras"
SEGMENTER_PATH = BASE_DIR / "models" / "plantseg_mobilenetv2_finetuned.keras"
LABELS_PATH = BASE_DIR / "reports" / "multicrop_clean_classes.json"

THRESHOLD = 0.35


class PlantPredictor:

    def __init__(self):
        print("Loading AI models...")

        self.classifier = tf.keras.models.load_model(
            CLASSIFIER_PATH, compile=False
        )

        self.segmenter = tf.keras.models.load_model(
            SEGMENTER_PATH, compile=False
        )

        with open(LABELS_PATH, "r", encoding="utf-8") as f:
            labels = json.load(f)

        if isinstance(labels, list):
            self.classes = labels

        elif isinstance(labels, dict) and "classes" in labels:
            self.classes = labels["classes"]

        elif isinstance(labels, dict):
            if all(str(k).isdigit() for k in labels):
                self.classes = [
                    labels[str(i)] for i in range(len(labels))
                ]
            else:
                self.classes = [
                    name for name, index in sorted(
                        labels.items(),
                        key=lambda item: item[1]
                    )
                ]
        else:
            raise ValueError("Invalid class labels format")

        if len(self.classes) != 39:
            raise ValueError("Expected 39 PlantVillage classes")
        print("Both AI models loaded successfully!")

    def predict(self, image):

        image = ImageOps.exif_transpose(image).convert("RGB")
        original_size = image.size

        # Classification input
        classifier_input = np.asarray(
            image.resize((224, 224)),
            dtype=np.float32
        )[None, ...]

        probabilities = self.classifier.predict(
            classifier_input, verbose=0
        )[0]

        index = int(np.argmax(probabilities))

        disease = self.classes[index]
        confidence = float(probabilities[index])

        # Segmentation input
        segmenter_input = np.asarray(
            image.resize((224, 224)),
            dtype=np.float32
        ) / 255.0

        segmenter_input = segmenter_input[None, ...]

        mask_prediction = self.segmenter.predict(
            segmenter_input, verbose=0
        )[0, :, :, 0]

        binary_mask = (
            mask_prediction >= THRESHOLD
        ).astype(np.uint8) * 255

        mask_image = Image.fromarray(binary_mask).resize(
            original_size,
            Image.Resampling.NEAREST
        )

        mask = np.asarray(mask_image) > 0

        original = np.asarray(image, dtype=np.float32)
        overlay = original.copy()

        # Red highlight on affected regions
        overlay[mask] = (
            0.55 * original[mask]
            + 0.45 * np.array([255, 0, 0])
        )

        result_image = Image.fromarray(
            np.clip(overlay, 0, 255).astype(np.uint8)
        )

        buffer = io.BytesIO()
        result_image.save(buffer, format="PNG")

        encoded = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        return {
            "disease": disease.replace("_", " ").title(),
            "confidence": round(confidence * 100, 2),
            "overlay_image": encoded
        }
