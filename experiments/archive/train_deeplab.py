
import tensorflow as tf
from tensorflow.keras import layers, Model

from src.mobilenet_segmentation import create_dataset
from src.train_segmenter import combined_loss, dice_score

MODEL_PATH = "models/plantseg_deeplab.keras"

tf.keras.utils.set_random_seed(42)


# Simple convolution block
def conv(x, filters, dilation=1):
    return layers.Conv2D(
        filters,
        3,
        padding="same",
        dilation_rate=dilation,
        activation="relu"
    )(x)


# ASPP: detect patterns at different scales
def aspp(x):
    a = layers.Conv2D(
        64, 1, activation="relu"
    )(x)

    b = conv(x, 64, dilation=2)
    c = conv(x, 64, dilation=4)
    d = conv(x, 64, dilation=6)

    x = layers.Concatenate()([a, b, c, d])

    return layers.Conv2D(
        64, 1, activation="relu"
    )(x)


def build_deeplab():

    inputs = layers.Input((224, 224, 3))

    # Convert [0, 1] pixels to [-1, 1]
    x = layers.Rescaling(2.0, offset=-1.0)(inputs)

    # Pretrained MobileNetV2
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    base.trainable = False

    encoder = Model(
        base.input,
        [
            base.get_layer("block_3_expand_relu").output,
            base.get_layer("block_13_expand_relu").output
        ],
        name="encoder"
    )

    low, high = encoder(x, training=False)

    # Different scale features
    x = aspp(high)

    # Decoder
    x = layers.UpSampling2D(
        size=4, interpolation="bilinear"
    )(x)

    low = layers.Conv2D(
        32, 1, activation="relu"
    )(low)

    x = layers.Concatenate()([x, low])

    x = conv(x, 64)
    x = conv(x, 64)

    x = layers.UpSampling2D(
        size=4, interpolation="bilinear"
    )(x)

    outputs = layers.Conv2D(
        1, 1, activation="sigmoid"
    )(x)

    return Model(inputs, outputs)


def main():

    train_ds = create_dataset("train", training=True)
    val_ds = create_dataset("val")

    model = build_deeplab()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.0003),
        loss=combined_loss,
        metrics=[dice_score]
    )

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
            patience=4,
            restore_best_weights=True
        )
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=12,
        callbacks=callbacks
    )

    best = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    best.compile(
        optimizer="adam",
        loss=combined_loss,
        metrics=[dice_score]
    )

    loss, dice = best.evaluate(val_ds)

    print("\nDEEPLABV3+ VALIDATION RESULTS")
    print("Validation Loss:", round(loss, 4))
    print("Validation Dice:", round(dice, 4))
    print("Saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
