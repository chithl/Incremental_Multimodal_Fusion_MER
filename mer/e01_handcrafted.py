"""
E1 Runner: CSV Feature-based Music Emotion Recognition.
Pipeline: Audio → ZCR + RMS + MFCC (+ delta) → StandardScaler → FC / CNN_1D
Evaluation: Stratified 5-Fold CV, 2 conditions (Baseline vs Augmented).

Usage:
    python e01_handcrafted.py --data_dir /path/to/mirex/audio
"""

import os
import sys
import argparse
import numpy as np
import logging
import time
from datetime import datetime

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import (
    get_config_snapshot,
    AUDIO_DIR,
    SAMPLE_RATE,
    NUM_CLASSES,
    N_FOLDS,
    RANDOM_SEED,
    BATCH_SIZE,
    EPOCHS,
    RESULTS_DIR,
)
from utils.data_loader import (
    load_audio_dataset,
    setup_approach_logging,
    teardown_approach_logging,
)
from utils.result_utils import (
    aggregate_fold_results,
    build_result_entry,
    serialize_and_save_results, save_partial_results,
    visualize_after_training,
    visualize_comparison,
)
from preprocessing.audio_preprocessing import (
    preprocess_single_audio,
    filter_dataset_by_quality,
)
from preprocessing.augmentation import augment_train_set
from feature_extraction.csv_features import (
    extract_features_single,
    extract_features_batch,
    scale_features,
)
from models.fc_model import build_fc_model
from models.cnn1d_model import build_cnn1d_model
from training.trainer import get_callbacks, compute_balanced_class_weights
from evaluation.metrics import compute_all_metrics, compare_conditions
from sklearn.metrics import classification_report
from evaluation.visualization import set_run_dir
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, inner_val_split

logger = logging.getLogger(__name__)


def run_e01(audio_dir: str, n_folds=N_FOLDS, n_repeats=1):
    from sklearn.model_selection import StratifiedKFold
    from tensorflow.keras.utils import to_categorical
    import tensorflow as tf
    from collections import Counter

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"E1_{timestamp}")
    set_run_dir(run_dir)

    log_handler = setup_approach_logging("E1", run_dir)

    # ============================================================
    # 1. LOAD DATASET & QUALITY FILTERING
    # ============================================================
    logger.info("=" * 60)
    logger.info("E1: CSV FEATURES (ZCR + RMS + MFCC + delta)")
    logger.info("=" * 60)

    file_paths, labels = load_audio_dataset(audio_dir)
    file_paths, labels, _ = filter_dataset_by_quality(file_paths, labels)

    # ============================================================
    # 2. PREPROCESS AUDIO (resample + normalize 28s)
    # ============================================================
    logger.info("\n--- Audio preprocessing ---")
    X_audio, y_labels = [], []
    for i, (fp, label) in enumerate(zip(file_paths, labels)):
        y = preprocess_single_audio(fp)
        if y is not None:
            X_audio.append(y)
            y_labels.append(label)
        if (i + 1) % 100 == 0:
            logger.info(f"Processed {i + 1}/{len(file_paths)}")

    X_audio = np.array(X_audio)
    y_labels = np.array(y_labels)

    if y_labels.min() == 1:
        y_labels = y_labels - 1

    logger.info(f"Audio array shape: {X_audio.shape}")

    dataset_stats = {
        "total_samples": len(y_labels),
        "class_distribution": {
            str(k): v for k, v in dict(sorted(Counter(y_labels).items())).items()
        },
    }

    # ============================================================
    # 3. EXTRACT FEATURES (first pass, to determine input_dim)
    # ============================================================
    sample_features = extract_features_single(X_audio[0], SAMPLE_RATE)
    input_dim = len(sample_features)
    logger.info(f"Feature dimension per sample: {input_dim}")

    def augment_fn(X_train, y_train):
        return augment_train_set(
            X_train, y_train, class_aware=True, techniques=["noise", "pitch", "stretch"]
        )

    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    all_results = {}

    model_builders = [
        ("FC_CSV", lambda: build_fc_model(input_dim=input_dim)),
        ("CNN1D_CSV", lambda: build_cnn1d_model(input_length=input_dim)),
    ]

    for model_name, model_builder in model_builders:
        for condition in ["baseline", "augmented"]:
            logger.info(
                f"\n{'='*60}\nMODEL: {model_name} | CONDITION: {condition}\n{'='*60}"
            )

            fold_results = []
            all_y_true = []
            all_y_pred = []
            all_histories = []
            t_start = time.time()

            for fold, (train_idx, val_idx) in enumerate(skf.split(X_audio, y_labels)):
                logger.info(f"\n--- Fold {fold + 1}/{n_total_folds} ---")

                # seed per fold + validation split INSIDE the training portion
                set_global_seed(RANDOM_SEED + fold)
                fit_idx, iv_idx = inner_val_split(train_idx, y_labels, fold)
                X_train_audio, y_train_fold = X_audio[fit_idx], y_labels[fit_idx]
                X_val_audio, y_val_fold = X_audio[val_idx], y_labels[val_idx]
                X_iv_audio, y_iv_fold = X_audio[iv_idx], y_labels[iv_idx]

                if condition == "augmented":
                    X_train_audio, y_train_fold = augment_fn(
                        X_train_audio, y_train_fold
                    )

                logger.info("Extracting features...")
                X_train_feat = extract_features_batch(X_train_audio, SAMPLE_RATE)
                X_val_feat = extract_features_batch(X_val_audio, SAMPLE_RATE)
                X_iv_feat = extract_features_batch(X_iv_audio, SAMPLE_RATE)

                X_train_scaled, X_val_scaled, _sc = scale_features(
                    X_train_feat, X_val_feat
                )
                X_iv_scaled = _sc.transform(X_iv_feat)

                if "CNN1D" in model_name:
                    X_train_input = np.expand_dims(X_train_scaled, axis=2)
                    X_val_input = np.expand_dims(X_val_scaled, axis=2)
                    X_iv_input = np.expand_dims(X_iv_scaled, axis=2)
                else:
                    X_train_input = X_train_scaled
                    X_val_input = X_val_scaled
                    X_iv_input = X_iv_scaled

                model = model_builder()
                class_weights = (
                    compute_balanced_class_weights(y_train_fold)
                    if condition == "baseline"
                    else None
                )

                y_train_cat = to_categorical(y_train_fold, num_classes=NUM_CLASSES)
                y_iv_cat = to_categorical(y_iv_fold, num_classes=NUM_CLASSES)

                callbacks = get_callbacks(fold, f"{model_name}_{condition}")

                history = model.fit(
                    X_train_input,
                    y_train_cat,
                    validation_data=(X_iv_input, y_iv_cat),   # inner validation set
                    batch_size=BATCH_SIZE,
                    epochs=EPOCHS,
                    callbacks=callbacks,
                    class_weight=class_weights,
                    verbose=1,
                )

                all_histories.append(history.history)
                y_pred = np.argmax(model.predict(X_val_input, verbose=0), axis=1)

                all_y_true.extend(y_val_fold.tolist())
                all_y_pred.extend(y_pred.tolist())

                fold_metrics = compute_all_metrics(y_val_fold, y_pred)
                report_dict = classification_report(
                    y_val_fold, y_pred, output_dict=True,
                    labels=[0, 1, 2, 3, 4],
                    target_names=["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"],
                    zero_division=0,
                )
                fold_metrics["f1_per_class"] = {
                    "Dynamic":  report_dict["Dynamic"]["f1-score"],
                    "Happy":    report_dict["Happy"]["f1-score"],
                    "Sad":      report_dict["Sad"]["f1-score"],
                    "Relaxing": report_dict["Relaxing"]["f1-score"],
                    "Anxious":  report_dict["Anxious"]["f1-score"],
                }
                fold_results.append(fold_metrics)
                logger.info(
                    f"Fold {fold + 1}: Acc={fold_metrics['accuracy']:.4f}, F1w={fold_metrics['f1_weighted']:.4f}"
                )

                del model
                tf.keras.backend.clear_session()

            training_time_seconds = time.time() - t_start
            result_key = f"{model_name}_{condition}"

            mean_metrics = aggregate_fold_results(fold_results)

            all_results[result_key] = build_result_entry(
                model_name,
                condition,
                fold_results,
                mean_metrics,
                all_y_true,
                all_y_pred,
                all_histories,
                training_time_seconds,
            )
            save_partial_results(all_results, "E1", timestamp, results_dir=run_dir)

            logger.info(
                f"\n{result_key}: Acc={mean_metrics['accuracy_mean']:.4f}±{mean_metrics['accuracy_std']:.4f}, F1w={mean_metrics['f1_weighted_mean']:.4f}±{mean_metrics['f1_weighted_std']:.4f}"
            )
            visualize_after_training(all_histories, all_y_true, all_y_pred, result_key)

    # ============================================================
    # 4. COMPARE & SAVE RESULTS
    # ============================================================
    logger.info("\n" + "=" * 60 + "\nE1 RESULT COMPARISON\n" + "=" * 60)

    visualize_comparison(
        all_results, [m for m, _ in model_builders], compare_fn=compare_conditions
    )

    serialize_and_save_results(
        all_results=all_results,
        approach_name="E1",
        timestamp=timestamp,
        extra_data={"dataset_stats": dataset_stats, "config": get_config_snapshot("E1", n_folds=n_folds, n_repeats=n_repeats)},
        results_dir=run_dir,
    )

    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E1: CSV Features MER")

    parser.add_argument(
        "--data_dir",
        type=str,
        default=AUDIO_DIR,
        help="Directory with the audio files (audio/*.mp3)",
    )
    add_cv_args(parser)
    args = parser.parse_args()
    run_e01(args.data_dir, n_folds=args.n_folds, n_repeats=args.n_repeats)