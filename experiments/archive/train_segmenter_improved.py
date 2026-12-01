
from pathlib import Path
import tensorflow as tf

from src.config import SEED
from src.segmentation_dataset import create_dataset
from src.train_segmenter import (
    build_unet,
    dice_score,
    combined_loss
)

tf.keras.utils.set_random_seed(SEED)

MODEL_PATH = "models/plantseg_unet_improved.keras"

# Load datasets
train_ds = create_dataset(
    "train", training=True
)
val_ds = create_dataset("val")

# Build a fresh U-Net
model = build_unet()

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0003
    ),
    loss=combined_loss,
    metrics=[dice_score]
)

model.summary()

Path("models").mkdir(exist_ok=True)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_dice_score",
        mode="max",
        save_best_only=True
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_dice_score",
        mode="max",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3
    )
]

# Train improved U-Net
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    callbacks=callbacks
)

# Load best saved checkpoint
best_model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "combined_loss": combined_loss,
        "dice_score": dice_score
    }
)

loss, dice = best_model.evaluate(val_ds)

print("\nIMPROVED U-NET VALIDATION RESULTS")
print("Validation Loss:", round(loss, 4))
print("Validation Dice:", round(dice, 4))
print("Saved model:", MODEL_PATH)
