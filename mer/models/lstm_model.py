"""
LSTM Model (E3 — VGGish embeddings).
Takes sequences of VGGish embeddings (n_patches, 128) and classifies the emotion.

Changes from the original model of the reference Kaggle notebook (mohannadaymansalah):
- Original: LSTM(32) → Flatten → Dense(5). Only 28,613 parameters.
  Problem: too simple, no Dropout/regularization.
- Change: stacked LSTM (64 → 32) + recurrent_dropout + Dropout layer.

Input: (n_patches, 128) — temporal sequence of VGGish embeddings.
For 28 s of audio: n_patches ≈ 29, each patch = 0.96 s of audio.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, Input, BatchNormalization
)
from tensorflow.keras.optimizers import Adam

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import NUM_CLASSES, LEARNING_RATE, LOSS_FUNCTION


def build_lstm_model(
    input_shape: tuple,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = LEARNING_RATE
):
    """
    Build stacked LSTM model.

    Architecture (modified):
        LSTM(64, return_sequences=True, recurrent_dropout=0.2)
        → Dropout(0.3)
        → LSTM(32, recurrent_dropout=0.2)
        → Dense(5, Softmax)

    Args:
        input_shape: (n_timesteps, n_features), e.g. (29, 128)
        num_classes: number of classes (5)
        learning_rate: learning rate

    Returns:
        Compiled Keras Model
    """
    model = Sequential([
        Input(shape=input_shape),

        # LSTM layer 1: returns the sequence for the next layer
        LSTM(
            64,
            return_sequences=True,
            recurrent_dropout=0.2
        ),
        Dropout(0.3),

        # LSTM layer 2: returns only the last output
        LSTM(
            32,
            return_sequences=False,
            recurrent_dropout=0.2
        ),

        # Classification head
        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=LOSS_FUNCTION,
        metrics=['accuracy']
    )

    return model


if __name__ == "__main__":
    import os
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    # Test with the VGGish embedding shape
    model = build_lstm_model(input_shape=(29, 128))
    model.summary()
    print(f"\nTotal params: {model.count_params():,}")

    # Quick forward pass
    import numpy as np
    x_dummy = np.random.randn(2, 29, 128).astype('float32')
    pred = model.predict(x_dummy, verbose=0)
    print(f"Forward pass: input {x_dummy.shape} → output {pred.shape}")
    print(f"Pred sum: {pred[0].sum():.4f} (should be 1.0)")
