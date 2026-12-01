
import tensorflow as tf
from tensorflow.keras import layers, Model
from pathlib import Path

from src.config import SEED
from src.segmentation_dataset import (
    create_dataset,
    IMAGE_SIZE
)

tf.keras.utils.set_random_seed(SEED)


# 1. Convolution block
def conv_block(x, filters):

    x = layers.Conv2D(
        filters, 3,
        padding="same",
        activation="relu"
    )(x)

    x = layers.Conv2D(
        filters, 3,
        padding="same",
        activation="relu"
    )(x)

    return x


# 2. Build U-Net model
def build_unet():

    inputs = layers.Input(
        shape=(*IMAGE_SIZE, 3)
    )

    # Encoder
    c1 = conv_block(inputs, 16)
    p1 = layers.MaxPooling2D()(c1)

    c2 = conv_block(p1, 32)
    p2 = layers.MaxPooling2D()(c2)

    c3 = conv_block(p2, 64)
    p3 = layers.MaxPooling2D()(c3)

    c4 = conv_block(p3, 128)
    p4 = layers.MaxPooling2D()(c4)

    # Bottleneck
    b = conv_block(p4, 256)

    # Decoder
    u4 = layers.UpSampling2D()(b)
    u4 = layers.Concatenate()([u4, c4])
    d4 = conv_block(u4, 128)

    u3 = layers.UpSampling2D()(d4)
    u3 = layers.Concatenate()([u3, c3])
    d3 = conv_block(u3, 64)

    u2 = layers.UpSampling2D()(d3)
    u2 = layers.Concatenate()([u2, c2])
    d2 = conv_block(u2, 32)

    u1 = layers.UpSampling2D()(d2)
    u1 = layers.Concatenate()([u1, c1])
    d1 = conv_block(u1, 16)

    # Binary mask: disease probability per pixel
    outputs = layers.Conv2D(
        1, 1, activation="sigmoid"
    )(d1)

    return Model(inputs, outputs)


# 3. Dice score metric
@tf.keras.utils.register_keras_serializable(
    package="PlantVision"
)
def dice_score(y_true, y_pred):

    y_pred = tf.cast(y_pred > 0.5, tf.float32)
    y_true = tf.cast(y_true, tf.float32)

    intersection = tf.reduce_sum(
        y_true * y_pred, axis=[1, 2, 3]
    )

    total = (
        tf.reduce_sum(y_true, axis=[1, 2, 3])
        + tf.reduce_sum(y_pred, axis=[1, 2, 3])
    )

    dice = (2.0 * intersection + 1e-6) / (
        total + 1e-6
    )

    return tf.reduce_mean(dice)


# 4. Training loss: BCE + soft Dice Loss
@tf.keras.utils.register_keras_serializable(
    package="PlantVision"
)
def combined_loss(y_true, y_pred):

    bce = tf.keras.losses.binary_crossentropy(
        y_true, y_pred
    )
    bce = tf.reduce_mean(bce)

    intersection = tf.reduce_sum(
        y_true * y_pred, axis=[1, 2, 3]
    )

    total = (
        tf.reduce_sum(y_true, axis=[1, 2, 3])
        + tf.reduce_sum(y_pred, axis=[1, 2, 3])
    )

    soft_dice = (2.0 * intersection + 1e-6) / (
        total + 1e-6
    )

    dice_loss = 1.0 - tf.reduce_mean(soft_dice)

    return bce + dice_loss


def main():

    # Load datasets
    train_ds = create_dataset(
        "train", training=True
    )
    val_ds = create_dataset("val")

    # Create U-Net
    model = build_unet()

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
            "models/plantseg_unet.keras",
            monitor="val_dice_score",
            mode="max",
            save_best_only=True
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
            patience=2
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=12,
        callbacks=callbacks
    )

    # Load best saved checkpoint
    best_model = tf.keras.models.load_model(
        "models/plantseg_unet.keras"
    )

    loss, dice = best_model.evaluate(val_ds)

    print("\nFINAL U-NET VALIDATION RESULTS")
    print("Validation Loss:", round(loss, 4))
    print("Validation Dice:", round(dice, 4))
    print("Model saved: models/plantseg_unet.keras")


if __name__ == "__main__":
    main()
