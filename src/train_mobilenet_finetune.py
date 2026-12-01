
from pathlib import Path

import tensorflow as tf

from src.config import SEED
from src.mobilenet_segmentation import create_dataset
from src.train_segmenter import combined_loss, dice_score

tf.keras.utils.set_random_seed(SEED)

OLD_MODEL = "models/plantseg_mobilenetv2_unet.keras"
NEW_MODEL = "models/plantseg_mobilenetv2_finetuned.keras"

# 1. Load previously trained model
model = tf.keras.models.load_model(
    OLD_MODEL,
    compile=False
)

# 2. Get MobileNetV2 encoder
encoder = model.get_layer("mobilenetv2_encoder")

# Make encoder eligible for fine-tuning
encoder.trainable = True

# Freeze all encoder layers initially
for layer in encoder.layers:
    layer.trainable = False

# Unfreeze last 20 layers, except BatchNormalization
for layer in encoder.layers[-20:]:
    if not isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = True

# 3. Count trainable encoder layers
trainable_layers = [
    layer.name
    for layer in encoder.layers
    if layer.trainable
]

print("\nFINE-TUNING CONFIGURATION")
print("Trainable encoder layers:", len(trainable_layers))
print("Trainable parameters:", sum(
    int(tf.size(w))
    for w in model.trainable_weights
))

# 4. Compile with low learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss=combined_loss,
    metrics=[dice_score]
)

# 5. Same cleaned PlantSeg dataset
train_ds = create_dataset(
    "train",
    training=True
)
val_ds = create_dataset("val")

Path("models").mkdir(exist_ok=True)

# 6. Callbacks
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        NEW_MODEL,
        monitor="val_dice_score",
        mode="max",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_dice_score",
        mode="max",
        patience=4,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7
    )
]

# 7. Fine-tune
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=8,
    callbacks=callbacks
)

# 8. Evaluate saved best checkpoint
best_model = tf.keras.models.load_model(
    NEW_MODEL,
    compile=False
)

best_model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss=combined_loss,
    metrics=[dice_score]
)

loss, dice = best_model.evaluate(
    val_ds,
    verbose=1
)

print("\nFINE-TUNED MOBILENETV2 RESULTS")
print("Validation Loss:", round(loss, 4))
print("Validation Dice:", round(dice, 4))
print("Saved model:", NEW_MODEL)
