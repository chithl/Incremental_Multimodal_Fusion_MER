"""
Training Framework with Stratified K-Fold Cross-Validation.
Supports 2 conditions: Baseline (no augmentation) vs Augmented.

Ref: Panda et al. (2012, 2015) use 20 repetitions × 10-fold CV on MIREX.
     This code uses repeated stratified 5-fold CV.
"""

import os
import numpy as np
import logging
from typing import Callable, Dict, List, Tuple, Optional

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    NUM_CLASSES, N_FOLDS, RANDOM_SEED, BATCH_SIZE, EPOCHS,
    EARLY_STOPPING_PATIENCE, REDUCE_LR_PATIENCE,
    REDUCE_LR_FACTOR, REDUCE_LR_MIN, CHECKPOINT_DIR
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_callbacks(
    fold: int,
    model_name: str,
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE,
) -> list:
    """
    Builds the list of training callbacks.

    Args:
        fold: current fold (0-indexed)
        model_name: model name (used for the checkpoint file name)
        early_stopping_patience: overrides EARLY_STOPPING_PATIENCE for a given configuration

    Returns:
        List of Keras callbacks
    """
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"{model_name}_fold{fold + 1}_best.keras"
    )

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=REDUCE_LR_MIN,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=0
        )
    ]
    return callbacks


def compute_balanced_class_weights(y: np.ndarray) -> dict:
    """
    Computes class weights to handle class imbalance.
    Used for Condition 1 (Baseline, no augmentation).

    Args:
        y: label array (integer labels, not one-hot)

    Returns:
        Dictionary {class_index: weight}
    """
    classes = np.unique(y)
    weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=y
    )
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}
    logger.info(f"Class weights: {class_weights}")
    return class_weights


def train_single_fold(
    model: Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    fold: int,
    model_name: str,
    class_weights: Optional[dict] = None,
    batch_size: int = BATCH_SIZE,
    epochs: int = EPOCHS
) -> Tuple[Model, dict]:
    """
    Trains the model on 1 fold.

    Args:
        model: compiled Keras model
        X_train, y_train: training data (y not one-hot)
        X_val, y_val: validation data (y not one-hot)
        fold: fold index (0-indexed)
        model_name: model name
        class_weights: dictionary class weights (for the Baseline condition)
        batch_size: batch size
        epochs: maximum number of epochs

    Returns:
        Tuple (trained_model, history_dict)
    """
    # One-hot encode labels
    y_train_cat = to_categorical(y_train, num_classes=NUM_CLASSES)
    y_val_cat = to_categorical(y_val, num_classes=NUM_CLASSES)

    callbacks = get_callbacks(fold, model_name)

    logger.info(
        f"[{model_name}] Fold {fold + 1}/{N_FOLDS}: "
        f"Train={len(X_train)}, Val={len(X_val)}"
    )

    history = model.fit(
        X_train, y_train_cat,
        validation_data=(X_val, y_val_cat),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )

    return model, history.history


def run_kfold_cv(
    X: np.ndarray,
    y: np.ndarray,
    model_builder: Callable,
    model_name: str,
    augment_fn: Optional[Callable] = None,
    feature_extractor: Optional[Callable] = None,
    n_folds: int = N_FOLDS,
    random_seed: int = RANDOM_SEED
) -> Dict:
    """
    Runs a complete stratified K-fold cross-validation.
    Supports 2 conditions: Baseline (augment_fn=None) and Augmented.

    Args:
        X: all input data (audio arrays or features)
        y: all labels (integer labels)
        model_builder: function that builds a new model (called every fold to reset the weights).
                       Signature: model_builder() -> compiled Keras Model
        model_name: model name for logging and checkpoints
        augment_fn: augmentation function. Signature:
                    augment_fn(X_train, y_train) -> (X_aug, y_aug)
                    If None = Baseline condition (no augmentation)
        feature_extractor: function that extracts features from raw audio.
                          Signature: feature_extractor(X_audio) -> X_features
                          If None = X already holds features
        n_folds: number of folds
        random_seed: random seed for reproducibility

    Returns:
        Dictionary with the aggregated results:
        {
            "model_name": str,
            "condition": str,
            "fold_results": List[Dict],  # result of each fold
            "mean_metrics": Dict,        # mean ± std over the folds
            "all_y_true": List,          # pooled ground truth
            "all_y_pred": List,          # pooled predictions
        }
    """
    condition = "augmented" if augment_fn is not None else "baseline"
    logger.info(f"\n{'='*60}")
    logger.info(f"START {n_folds}-FOLD CV: {model_name} ({condition})")
    logger.info(f"{'='*60}")

    skf = StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=random_seed
    )

    fold_results = []
    all_y_true = []
    all_y_pred = []
    all_histories = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        logger.info(f"\n--- Fold {fold + 1}/{n_folds} ---")

        # Split data
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]

        class_weights = None

        # Augmentation (training set only)
        if augment_fn is not None:
            X_train_fold, y_train_fold = augment_fn(X_train_fold, y_train_fold)
        else:
            # Baseline: class_weight compensates the imbalance
            class_weights = compute_balanced_class_weights(y_train_fold)

        # Feature extraction (if needed)
        if feature_extractor is not None:
            logger.info("Extracting features...")
            X_train_fold = feature_extractor(X_train_fold)
            X_val_fold = feature_extractor(X_val_fold)

        # New model for every fold (reset weights)
        model = model_builder()

        # Train
        trained_model, history = train_single_fold(
            model=model,
            X_train=X_train_fold,
            y_train=y_train_fold,
            X_val=X_val_fold,
            y_val=y_val_fold,
            fold=fold,
            model_name=f"{model_name}_{condition}",
            class_weights=class_weights
        )

        all_histories.append(history)

        # Evaluate
        y_val_cat = to_categorical(y_val_fold, num_classes=NUM_CLASSES)
        y_pred_probs = trained_model.predict(X_val_fold, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)

        all_y_true.extend(y_val_fold.tolist())
        all_y_pred.extend(y_pred.tolist())

        # Metrics of this fold
        from evaluation.metrics import compute_all_metrics
        fold_metrics = compute_all_metrics(y_val_fold, y_pred)
        fold_results.append(fold_metrics)

        logger.info(
            f"Fold {fold + 1} — "
            f"Accuracy: {fold_metrics['accuracy']:.4f}, "
            f"F1_weighted: {fold_metrics['f1_weighted']:.4f}, "
            f"F1_macro: {fold_metrics['f1_macro']:.4f}"
        )

        # Free memory
        del model, trained_model
        tf.keras.backend.clear_session()

    # Aggregate the results over the folds
    metric_names = fold_results[0].keys()
    mean_metrics = {}
    for metric in metric_names:
        if metric == "confusion_matrix":
            continue
        values = [fr[metric] for fr in fold_results]
        mean_metrics[f"{metric}_mean"] = np.mean(values)
        # sample std (ddof=1) — consistent with utils.result_utils.aggregate_fold_results()
        mean_metrics[f"{metric}_std"] = (
            float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        )

    logger.info(f"\n{'='*60}")
    logger.info(f"AGGREGATED RESULTS: {model_name} ({condition})")
    logger.info(f"{'='*60}")
    logger.info(
        f"Accuracy: {mean_metrics['accuracy_mean']:.4f} "
        f"± {mean_metrics['accuracy_std']:.4f}"
    )
    logger.info(
        f"F1 Weighted: {mean_metrics['f1_weighted_mean']:.4f} "
        f"± {mean_metrics['f1_weighted_std']:.4f}"
    )
    logger.info(
        f"F1 Macro: {mean_metrics['f1_macro_mean']:.4f} "
        f"± {mean_metrics['f1_macro_std']:.4f}"
    )

    return {
        "model_name": model_name,
        "condition": condition,
        "fold_results": fold_results,
        "mean_metrics": mean_metrics,
        "all_y_true": all_y_true,
        "all_y_pred": all_y_pred,
        "all_histories": all_histories,
    }
