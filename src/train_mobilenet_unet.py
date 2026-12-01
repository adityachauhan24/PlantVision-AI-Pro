
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, Model

from src.config import SEED
from src.mobilenet_segmentation import create_dataset
from src.train_segmenter import combined_loss, dice_score

tf.keras.utils.set_random_seed(SEED)

MODEL_PATH = "models/plantseg_mobilenetv2_unet.keras"


def conv_block(x, filters):

    x = layers.Conv2D(
        filters, 3, padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        filters, 3, padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    return x


def decoder_block(x, skip, filters):

    x = layers.UpSampling2D(
        size=(2, 2),
        interpolation="bilinear"
    )(x)

    x = layers.Concatenate()([x, skip])

    return conv_block(x, filters)


def build_model():

    inputs = layers.Input(shape=(224, 224, 3))

    # Our dataset is in [0, 1].
    # MobileNetV2 expects [-1, 1].
    x = layers.Rescaling(
        scale=2.0,
        offset=-1.0
    )(inputs)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    skip_layers = [
        "block_1_expand_relu",   # 112 x 112
        "block_3_expand_relu",   # 56 x 56
        "block_6_expand_relu",   # 28 x 28
        "block_13_expand_relu",  # 14 x 14
        "block_16_project"       # 7 x 7
    ]

    outputs = [
        base.get_layer(name).output
        for name in skip_layers
    ]

    encoder = Model(
        inputs=base.input,
        outputs=outputs,
        name="mobilenetv2_encoder"
    )

    # Stage 1: Freeze pretrained encoder
    encoder.trainable = False

    s1, s2, s3, s4, bottleneck = encoder(
        x,
        training=False
    )

    # U-Net decoder
    d1 = decoder_block(bottleneck, s4, 128)
    d2 = decoder_block(d1, s3, 64)
    d3 = decoder_block(d2, s2, 32)
    d4 = decoder_block(d3, s1, 24)

    d5 = layers.UpSampling2D(
        size=(2, 2),
        interpolation="bilinear"
    )(d4)

    d5 = conv_block(d5, 16)

    # Pixel-wise disease probability
    mask = layers.Conv2D(
        1, 1, activation="sigmoid"
    )(d5)

    return Model(
        inputs,
        mask,
        name="MobileNetV2_UNet"
    )


def main():

    train_ds = create_dataset(
        "train",
        training=True
    )

    val_ds = create_dataset("val")

    model = build_model()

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
            patience=3,
            min_lr=1e-6
        )
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        callbacks=callbacks
    )

    best_model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    best_model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss=combined_loss,
        metrics=[dice_score]
    )

    loss, dice = best_model.evaluate(
        val_ds,
        verbose=1
    )

    print("\nMOBILENETV2 U-NET RESULTS")
    print("Validation Loss:", round(loss, 4))
    print("Validation Dice:", round(dice, 4))
    print("Saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
