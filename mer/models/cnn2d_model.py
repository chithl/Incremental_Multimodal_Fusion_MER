"""
CNN 2D Model.
Used for E3 (VGGish embeddings) and E5 (Mel spectrogram).

Changes from the original model of the reference Kaggle notebook (mohannadaymansalah):
- Original: 2 Conv2D blocks → Flatten(24576) → Dense(64). Creates 1.57M parameters
  in 1 layer, a high risk of overfitting on a small dataset.
- Change: GlobalAveragePooling2D instead of Flatten.
  Far fewer parameters, a standard technique in modern CNNs (Network in Network, Lin et al. 2014).

Input shapes:
  - E3 (VGGish): (n_patches, 128, 1) ≈ (29, 128, 1)
  - E5 (Mel Spec): (128, 1212, 1) or (224, 224, 3) for transfer learning
"""

from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, BatchNormalization, MaxPooling2D,
    Dropout, Dense, Input, GlobalAveragePooling2D
)
from tensorflow.keras.optimizers import Adam

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import NUM_CLASSES, LEARNING_RATE, LOSS_FUNCTION


def build_cnn2d_model(
    input_shape: tuple,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = LEARNING_RATE
):
    """
    Builds the CNN_2D model with GlobalAveragePooling2D.

    Architecture (modified):
        Conv2D(32, 3×3) → BatchNorm → MaxPool(2×2)
        → Conv2D(64, 3×3) → BatchNorm → MaxPool(2×2)
        → Dropout(0.3) → GlobalAveragePooling2D
        → Dense(64, ReLU) → Dropout(0.3)
        → Dense(num_classes, Softmax)

    Args:
        input_shape: input shape, e.g. (29, 128, 1) or (128, 1212, 1)
        num_classes: number of classes (5)
        learning_rate: learning rate

    Returns:
        Compiled Keras Model
    """
    model = Sequential([
        Input(shape=input_shape),

        # Block 1: 32 filters
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2), strides=(2, 2), padding='same'),

        # Block 2: 64 filters
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2), strides=(2, 2), padding='same'),

        Dropout(0.3),

        # GlobalAveragePooling instead of Flatten
        # Far fewer parameters than Flatten + Dense
        GlobalAveragePooling2D(),

        # Classification head
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=LOSS_FUNCTION,
        metrics=['accuracy']
    )

    return model


def build_cnn1d_model(
    input_shape: tuple,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = LEARNING_RATE
):
    """
    Builds a Conv1D model for sequences of VGGish embeddings (n_patches, 128).

    CNN2D does not suit VGGish because the dimensions of the embedding vector
    have no local spatial relation (unlike the pixels of an image).
    A Conv1D along the time axis (patches) matches their meaning.

    Architecture:
        Conv1D(64, 3) → BatchNorm → MaxPool(2)
        → Conv1D(128, 3) → BatchNorm → MaxPool(2)
        → Dropout(0.3) → GlobalAveragePooling1D
        → Dense(64, ReLU) → Dropout(0.3)
        → Dense(num_classes, Softmax)

    Args:
        input_shape: (n_patches, embedding_dim), e.g. (29, 128)
        num_classes: number of classes (5)
        learning_rate: learning rate

    Returns:
        Compiled Keras Model
    """
    from tensorflow.keras.layers import Conv1D, MaxPooling1D, GlobalAveragePooling1D

    model = Sequential([
        Input(shape=input_shape),

        Conv1D(64, 3, activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling1D(2, padding='same'),

        Conv1D(128, 3, activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling1D(2, padding='same'),

        Dropout(0.3),
        GlobalAveragePooling1D(),

        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax'),
    ])

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=LOSS_FUNCTION,
        metrics=['accuracy'],
    )

    return model


def build_transfer_model(
    base_model_name: str = "VGG16",
    input_shape: tuple = (224, 224, 3),
    num_classes: int = NUM_CLASSES,
    learning_rate: float = LEARNING_RATE,
    freeze_base: bool = True
):
    """
    Builds a transfer learning model (VGG16 or MobileNetV2).
    Uses pretrained ImageNet weights and adds a classification head.

    Architecture:
        Base model (pretrained, frozen) → GlobalAveragePooling2D
        → Dense(128, ReLU) → Dropout(0.3)
        → Dense(num_classes, Softmax)

    Args:
        base_model_name: "VGG16" or "MobileNetV2"
        input_shape: (224, 224, 3) for pretrained models
        num_classes: number of classes (5)
        learning_rate: learning rate
        freeze_base: freezes the base model weights

    Returns:
        Compiled Keras Model
    """
    from tensorflow.keras.applications import VGG16, MobileNetV2
    from tensorflow.keras.layers import Flatten
    import tensorflow as tf

    # Choose the base model
    if base_model_name.upper() == "VGG16":
        base = VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
    elif base_model_name.upper() == "MOBILENETV2":
        base = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
    else:
        raise ValueError(f"Unsupported base model: {base_model_name}")

    # Freeze base model
    if freeze_base:
        base.trainable = False

    # Build full model
    inputs = Input(shape=input_shape)
    x = base(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=LOSS_FUNCTION,
        metrics=['accuracy']
    )

    trainable = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    logger_msg = (
        f"{base_model_name}: total={model.count_params():,}, "
        f"trainable={trainable:,}, frozen={non_trainable:,}"
    )
    print(logger_msg)

    return model


if __name__ == "__main__":
    import os
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    # Test CNN_2D for VGGish embeddings
    print("=== CNN_2D for VGGish ===")
    model_vggish = build_cnn2d_model(input_shape=(29, 128, 1))
    model_vggish.summary()

    print("\n=== CNN_2D for Mel Spectrogram ===")
    model_mel = build_cnn2d_model(input_shape=(128, 1212, 1))
    print(f"Params: {model_mel.count_params():,}")

    print("\n=== VGG16 Transfer Learning ===")
    model_vgg16 = build_transfer_model("VGG16")
    print(f"Total params: {model_vgg16.count_params():,}")

    print("\n=== MobileNetV2 Transfer Learning ===")
    model_mobile = build_transfer_model("MobileNetV2")
    print(f"Total params: {model_mobile.count_params():,}")
