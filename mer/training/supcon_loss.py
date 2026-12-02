"""
Supervised Contrastive Loss (SupCon) — TensorFlow/Keras implementation.

Ref: Khosla et al. (2020) "Supervised Contrastive Learning." NeurIPS.
     https://arxiv.org/abs/2004.11362

Formula:
  L_sup = sum_{i} -1/|P(i)| * sum_{p in P(i)} log(
      exp(z_i · z_p / τ) / sum_{a != i} exp(z_i · z_a / τ)
  )
  P(i) = {j : j != i, y_j == y_i}  (positive set)
  τ = temperature (default 0.07)
"""

import tensorflow as tf


def supervised_contrastive_loss(
    labels: tf.Tensor,
    projections: tf.Tensor,
    temperature: float = 0.07,
) -> tf.Tensor:
    """
    Args:
        labels:      (batch_size,) integer class labels
        projections: (batch_size, dim) L2-normalized projection embeddings
        temperature: scalar τ

    Returns:
        scalar loss
    """
    batch_size = tf.shape(projections)[0]

    # Cosine similarity matrix (projections are already L2-normalized)
    sim = tf.matmul(projections, projections, transpose_b=True) / temperature  # (B, B)

    # Numerical stability: subtract the row maximum
    sim_max = tf.stop_gradient(tf.reduce_max(sim, axis=1, keepdims=True))
    sim = sim - sim_max

    # Mask: same class (True) but excluding self
    labels_col = tf.reshape(labels, [-1, 1])  # (B, 1)
    mask_pos = tf.equal(labels_col, tf.transpose(labels_col))           # (B, B) bool
    mask_self = tf.eye(batch_size, dtype=tf.bool)
    mask_pos = tf.logical_and(mask_pos, tf.logical_not(mask_self))     # positive pairs
    mask_neg = tf.logical_not(mask_self)                                # every pair except self

    exp_sim = tf.exp(sim)

    # Denominator: sum over all j != i
    denom = tf.reduce_sum(exp_sim * tf.cast(mask_neg, tf.float32), axis=1, keepdims=True)

    # log-prob for each positive pair
    log_prob = sim - tf.math.log(denom + 1e-8)  # (B, B)

    # Average log-prob over positives per anchor
    n_pos = tf.reduce_sum(tf.cast(mask_pos, tf.float32), axis=1)  # (B,)
    loss_per = -tf.reduce_sum(log_prob * tf.cast(mask_pos, tf.float32), axis=1)
    loss_per = loss_per / (n_pos + 1e-8)

    # Only anchors with at least 1 positive
    valid = tf.cast(n_pos > 0, tf.float32)
    loss = tf.reduce_sum(loss_per * valid) / (tf.reduce_sum(valid) + 1e-8)
    return loss


def build_encoder_cnn2d(input_shape: tuple, feature_dim: int = 256):
    """
    CNN2D encoder backbone for SupCon (no classification head).
    Input: Mel Spectrogram (n_mels, T, 1).
    Output: feature vector (feature_dim,) after GlobalAvgPool + Dense.
    """
    from tensorflow.keras import layers, Model, Input

    inputs = Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2), strides=(2, 2), padding="same")(x)

    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2), strides=(2, 2), padding="same")(x)

    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2), strides=(2, 2), padding="same")(x)

    x = layers.Dropout(0.3)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(feature_dim, activation="relu")(x)
    x = layers.BatchNormalization()(x)

    return Model(inputs, x, name="cnn2d_encoder")


def build_projection_head(feature_dim: int, projection_dim: int = 128):
    """
    MLP projection head: feature_dim → 256 → projection_dim (L2-normalized).
    Used only in Stage 1 (SupCon pre-training).
    """
    from tensorflow.keras import layers, Model, Input

    inputs = Input(shape=(feature_dim,))
    x = layers.Dense(256, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(projection_dim)(x)
    # L2 normalize so that cosine similarity = dot product
    x = layers.Lambda(lambda v: tf.math.l2_normalize(v, axis=1))(x)

    return Model(inputs, x, name="projection_head")
