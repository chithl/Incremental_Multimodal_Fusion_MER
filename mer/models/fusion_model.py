"""
Feature Fusion Model for E8.
Concatenates multi-modal features (VGGish + Mel + CSV) and passes through MLP.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from configs.config import NUM_CLASSES, FUSION_MLP_HIDDEN_DIM


def build_fusion_model(input_dim: int, hidden_dim: int = FUSION_MLP_HIDDEN_DIM) -> Model:
    """
    MLP fusion classifier.

    Args:
        input_dim:   Total concatenated feature dimension (e.g. 128+256+124=508)
        hidden_dim:  Width of hidden layers (from config FUSION_MLP_HIDDEN_DIM)

    Returns:
        Compiled Keras Model
    """
    inp = Input(shape=(input_dim,), name="fusion_input")
    x = layers.Dense(hidden_dim, activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(hidden_dim // 2, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="output")(x)

    model = Model(inp, out, name="fusion_model")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
