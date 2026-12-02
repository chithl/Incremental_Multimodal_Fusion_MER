"""
CNN 1D Model.
Used for E1 (CSV features) and E6 (Lyrics).

Changes from the original model of the reference Kaggle notebook:
- Original: Conv1D(16) → Conv1D(8) → Dense(8) → Dense(5).
  Problem: decreasing filters (16→8), Dense bottleneck too narrow (8 neurons).
- Change: increasing filters (32→64→128), wider Dense(64),
  one additional Conv1D block.

Ref: original architecture from a Kaggle notebook (mohannadaymansalah).
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, BatchNormalization, MaxPooling1D,
    Dropout, Flatten, Dense, Input, GlobalAveragePooling1D
)
from tensorflow.keras.optimizers import Adam

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import NUM_CLASSES, LEARNING_RATE, LOSS_FUNCTION


def build_cnn1d_model(
    input_length: int,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = LEARNING_RATE
):
    """
    Build CNN_1D model for E1 (CSV features).
    Input shape: (input_length, 1) — features reshaped into a 1D sequence.

    Architecture (modified):
        Conv1D(32, k=5) → BatchNorm → MaxPool(5, s=2)
        → Conv1D(64, k=3) → BatchNorm → MaxPool(3, s=2)
        → Conv1D(128, k=3) → BatchNorm → MaxPool(3, s=2)
        → Dropout(0.3)
        → Flatten → Dense(64, ReLU) → BatchNorm
        → Dense(num_classes, Softmax)

    Args:
        input_length: length of the feature vector (e.g. 124 for E1)
        num_classes: number of classes (5)
        learning_rate: learning rate for Adam

    Returns:
        Compiled Keras Model
    """
    model = Sequential([
        Input(shape=(input_length, 1)),

        # Block 1: 32 filters, kernel=5
        Conv1D(32, kernel_size=5, strides=1, padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling1D(pool_size=5, strides=2, padding='same'),

        # Block 2: 64 filters, kernel=3
        Conv1D(64, kernel_size=3, strides=1, padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling1D(pool_size=3, strides=2, padding='same'),

        # Block 3: 128 filters, kernel=3
        Conv1D(128, kernel_size=3, strides=1, padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling1D(pool_size=3, strides=2, padding='same'),

        Dropout(0.3),

        # Classification head
        # GlobalAveragePooling1D instead of Flatten greatly reduces the parameters.
        # Flatten on an input of ~74K would create >76M parameters, far too many for a small dataset.
        GlobalAveragePooling1D(),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=LOSS_FUNCTION,
        metrics=['accuracy']
    )

    return model


def build_cnn1d_text_model(
    vocab_size: int,
    embedding_dim: int,
    max_length: int,
    embedding_matrix=None,
    trainable_embedding: bool = False,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = LEARNING_RATE
):
    """
    Build CNN_1D model for E6 (Lyrics text classification).
    Uses an Embedding layer (pretrained GloVe) + Conv1D.

    Architecture:
        Embedding(GloVe 100-d) → Conv1D(64, k=5) → MaxPool
        → Conv1D(128, k=3) → GlobalMaxPooling1D
        → Dense(64, ReLU) → Dropout(0.3)
        → Dense(num_classes, Softmax)

    Args:
        vocab_size: vocabulary size
        embedding_dim: embedding dimension (100 for GloVe)
        max_length: sequence length after padding
        embedding_matrix: pretrained weights (GloVe)
        trainable_embedding: whether the embedding is fine-tuned
        num_classes: number of classes (5)
        learning_rate: learning rate

    Returns:
        Compiled Keras Model
    """
    from tensorflow.keras.layers import Embedding, GlobalMaxPooling1D

    model = Sequential()

    # Embedding layer
    if embedding_matrix is not None:
        model.add(Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            weights=[embedding_matrix],
            input_length=max_length,
            trainable=trainable_embedding
        ))
    else:
        model.add(Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            input_length=max_length
        ))

    # Conv1D blocks for text
    model.add(Conv1D(64, kernel_size=5, activation='relu', padding='same'))
    model.add(MaxPooling1D(pool_size=2))

    model.add(Conv1D(128, kernel_size=3, activation='relu', padding='same'))
    model.add(GlobalMaxPooling1D())

    # Classification head
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(num_classes, activation='softmax'))

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=LOSS_FUNCTION,
        metrics=['accuracy']
    )

    return model


if __name__ == "__main__":
    # Test CNN_1D for audio features
    model_audio = build_cnn1d_model(input_length=74710)
    model_audio.summary()
    print(f"\nCNN_1D (audio) total params: {model_audio.count_params():,}")

    print("\n" + "=" * 60)

    # Test CNN_1D for text
    model_text = build_cnn1d_text_model(
        vocab_size=10000,
        embedding_dim=100,
        max_length=200
    )
    model_text.summary()
    print(f"\nCNN_1D (text) total params: {model_text.count_params():,}")
