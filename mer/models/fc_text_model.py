"""
FC Model for Text/Lyrics Classification (E6).

Architecture:
    Embedding(GloVe 100-d, frozen) → GlobalAveragePooling1D
    → Dense(64, ReLU) → Dropout(0.3) → Dense(5, Softmax)

GlobalAveragePooling1D pools all word embeddings of the sequence
into one 100-d mean vector, suitable for the downstream FC.

Ref: MoodNet (Bhattacharya, 2018) uses 100-d word vectors on MIREX.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, GlobalAveragePooling1D,
    Dense, Dropout
)
from tensorflow.keras.optimizers import Adam

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import NUM_CLASSES, LEARNING_RATE, LOSS_FUNCTION


def build_fc_text_model(
    vocab_size: int,
    embedding_dim: int,
    max_length: int,
    embedding_matrix=None,
    trainable_embedding: bool = False,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = LEARNING_RATE
):
    """
    Builds the FC model for text classification with GloVe embeddings.

    Architecture:
        Embedding(GloVe 100-d) → GlobalAveragePooling1D
        → Dense(64, ReLU) → Dropout(0.3)
        → Dense(num_classes, Softmax)

    Args:
        vocab_size: vocabulary size
        embedding_dim: embedding dimension (100 for GloVe)
        max_length: sequence length after padding
        embedding_matrix: pretrained GloVe weights
        trainable_embedding: whether the embedding is fine-tuned
        num_classes: number of classes (5)
        learning_rate: learning rate

    Returns:
        Compiled Keras Model
    """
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

    # Global Average Pooling: sequence → vector
    model.add(GlobalAveragePooling1D())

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
    import os
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    model = build_fc_text_model(
        vocab_size=10000,
        embedding_dim=100,
        max_length=200
    )
    model.summary()
    print(f"\nTotal params: {model.count_params():,}")
