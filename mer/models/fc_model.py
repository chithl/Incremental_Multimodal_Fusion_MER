"""
Fully Connected (FC) Model.
Used to compare the performance of the approaches.

Changes from the original model of the reference Kaggle notebook (mohannadaymansalah):
- Original: Input → Flatten → Dense(4). Too simple (logistic regression).
- Change: hidden layers + Dropout + BatchNorm. Output fixed to 5 classes.

This model is reused by every configuration with different input shapes:
- E3 (VGGish): input (128,) after average pooling
- E5 (Mel Spec): input (128,) after average pooling
- E1 (CSV): input (n_features,) ~ 74,710
- E6 (Lyrics): uses its own architecture with an Embedding layer
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Dropout, BatchNormalization, Input
)
from tensorflow.keras.optimizers import Adam

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import NUM_CLASSES, LEARNING_RATE, LOSS_FUNCTION


def build_fc_model(
    input_dim: int,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = LEARNING_RATE
):
    """
    Builds the FC model for configurations that use 1-D feature vectors.

    Architecture:
        Input → Dense(256, ReLU) → BatchNorm → Dropout(0.3)
              → Dense(128, ReLU) → BatchNorm → Dropout(0.3)
              → Dense(num_classes, Softmax)

    Args:
        input_dim: number of input features
        num_classes: number of classes (5)
        learning_rate: learning rate for Adam optimizer

    Returns:
        Compiled Keras Model
    """
    model = Sequential([
        Input(shape=(input_dim,)),

        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),

        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),

        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=LOSS_FUNCTION,
        metrics=['accuracy']
    )

    return model


if __name__ == "__main__":
    # Test build
    model = build_fc_model(input_dim=74710)
    model.summary()
    print(f"\nTotal params: {model.count_params():,}")
