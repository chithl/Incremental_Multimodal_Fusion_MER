"""
E3 Runner: VGGish-based Music Emotion Recognition.
Pipeline: Audio → VGGish embeddings (128-d) → FC / CNN_2D / LSTM
Evaluation: Stratified 5-Fold CV, 2 conditions (Baseline vs Augmented).

Usage:
    python e03_vggish.py --data_dir /path/to/mirex/audio

Ref:
- VGGish: tensorflow/models/research/audioset/vggish (Google, 2017)
- Benchmark: Panda et al. (2012, 2015) on the 903 MIREX clips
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
    VGGISH_EMBEDDING_DIM,
    PANNS_EMBEDDING_DIM,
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
from feature_extraction.vggish_extractor import (
    extract_vggish_batch,
    prepare_for_fc as vggish_prepare_for_fc,
    prepare_for_fc_rich as vggish_prepare_for_fc_rich,
    prepare_for_lstm as vggish_prepare_for_lstm,
    extract_vggish_embeddings_single,
)
from models.fc_model import build_fc_model
from models.cnn2d_model import build_cnn1d_model
from models.lstm_model import build_lstm_model
from training.trainer import get_callbacks, compute_balanced_class_weights
from evaluation.metrics import compute_all_metrics, compare_conditions
from evaluation.visualization import set_run_dir
from sklearn.metrics import classification_report
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, inner_val_split

logger = logging.getLogger(__name__)


def run_e03(audio_dir: str, extractor: str = "vggish", approach_name: str = "E3", n_folds=N_FOLDS, n_repeats=1):
    """
    Runs the whole E3 pipeline.
    VGGish embeddings → FC / CNN1D / LSTM.

    Args:
        extractor: "vggish" (128-d) or "panns" (2048-d, E4)
        approach_name: name used for the result directory and the JSON
    """
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from sklearn.model_selection import StratifiedKFold
    from collections import Counter

    # ── Choose the extractor ────────────────────────────────────────
    if extractor == "panns":
        from feature_extraction.panns_extractor import (
            extract_panns_batch as _extract_batch,
            extract_panns_embeddings_single as _extract_single,
            prepare_for_fc, prepare_for_lstm,
        )
        embedding_dim = PANNS_EMBEDDING_DIM
        extractor_label = "PANNs CNN14 (2048-d)"
        prepare_for_fc_model = prepare_for_fc  # PANNs: keep existing pooling
        fc_input_dim = embedding_dim           # 2048
    else:
        from feature_extraction.vggish_extractor import (
            extract_vggish_batch as _extract_batch,
            extract_vggish_embeddings_single as _extract_single,
        )
        prepare_for_fc = vggish_prepare_for_fc
        prepare_for_lstm = vggish_prepare_for_lstm
        embedding_dim = VGGISH_EMBEDDING_DIM
        extractor_label = "VGGish (128-d)"
        # mean+std pooling → 256-d: richer features vs mean-only 128-d
        prepare_for_fc_model = vggish_prepare_for_fc_rich
        fc_input_dim = embedding_dim * 2       # 256

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"{approach_name}_{timestamp}")
    set_run_dir(run_dir)

    log_handler = setup_approach_logging(approach_name, run_dir)

    # ============================================================
    # 1. LOAD & PREPROCESS
    # ============================================================
    logger.info("=" * 60)
    logger.info(f"E3 [{extractor_label}]: AUDIO EMBEDDINGS → FC / CNN1D / LSTM")
    logger.info("=" * 60)

    file_paths, labels = load_audio_dataset(audio_dir)
    file_paths, labels, _ = filter_dataset_by_quality(file_paths, labels)

    # Preprocess audio
    logger.info("Audio preprocessing...")
    X_audio = []
    y_labels = []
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

    logger.info(f"Audio shape: {X_audio.shape}, Labels: {len(y_labels)}")

    # Build dataset_stats
    dataset_stats = {
        "total_samples": len(y_labels),
        "class_distribution": {
            str(k): v for k, v in dict(sorted(Counter(y_labels).items())).items()
        },
    }

    # ============================================================
    # 2. DEFINE MODELS
    # ============================================================
    sample_emb = _extract_single(X_audio[0], SAMPLE_RATE)
    n_patches = sample_emb.shape[0]
    logger.info(f"Extractor={extractor}, embedding_dim={embedding_dim}, patches={n_patches}")

    prefix = "PANNs" if extractor == "panns" else "VGGish"
    _fc_dim = fc_input_dim        # capture by value — avoid lambda closure over loop var
    _seq_dim = embedding_dim
    _n_patches = n_patches
    model_configs = {
        f"FC_{prefix}": {
            # VGGish: prepare_for_fc_rich (mean+std) → 256-d input
            # PANNs:  prepare_for_fc (existing)      → 2048-d input
            "builder": lambda dim=_fc_dim: build_fc_model(input_dim=dim),
            "prepare_fn": prepare_for_fc_model,
        },
        f"CNN1D_{prefix}": {
            "builder": lambda p=_n_patches, d=_seq_dim: build_cnn1d_model(
                input_shape=(p, d)
            ),
            "prepare_fn": prepare_for_lstm,
        },
        f"LSTM_{prefix}": {
            "builder": lambda p=_n_patches, d=_seq_dim: build_lstm_model(
                input_shape=(p, d)
            ),
            "prepare_fn": prepare_for_lstm,
        },
    }

    # ============================================================
    # 3. PRE-EXTRACT EMBEDDINGS (once for the whole dataset)
    # Avoids extracting 30 times (3 models × 2 conditions × 5 folds)
    # ============================================================
    logger.info(f"\nPre-extracting {extractor} embeddings for the whole dataset...")
    t_pre = time.time()
    X_emb_all = _extract_batch(X_audio, SAMPLE_RATE, target_patches=n_patches)
    logger.info(f"Pre-extraction done: {X_emb_all.shape} in {(time.time()-t_pre)/60:.1f} min")

    # ============================================================
    # 4. AUGMENTATION FUNCTION
    # ============================================================
    def augment_fn(X_train, y_train):
        return augment_train_set(
            X_train, y_train, class_aware=True, techniques=["noise", "pitch", "stretch"]
        )

    # ============================================================
    # 5. CROSS-VALIDATION LOOP
    # ============================================================
    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    all_results = {}

    for model_name, config in model_configs.items():
        for condition in ["baseline", "augmented"]:
            logger.info(f"\n{'='*60}")
            logger.info(f"MODEL: {model_name} | CONDITION: {condition}")
            logger.info(f"{'='*60}")

            fold_results = []
            all_y_true = []
            all_y_pred = []
            all_histories = []
            t_start = time.time()

            for fold, (train_idx, val_idx) in enumerate(skf.split(X_audio, y_labels)):
                logger.info(f"\n--- Fold {fold + 1}/{n_total_folds} ---")

                # seed per fold + validation split INSIDE the training portion.
                # val_idx is the test fold: used only for scoring.
                set_global_seed(RANDOM_SEED + fold)
                fit_idx, iv_idx = inner_val_split(train_idx, y_labels, fold)
                X_train_audio = X_audio[fit_idx]
                y_train_fold = y_labels[fit_idx]
                X_val_audio = X_audio[val_idx]
                y_val_fold = y_labels[val_idx]
                y_iv_fold = y_labels[iv_idx]

                # Use the pre-extracted embeddings, extract only the augmented samples
                X_train_emb = X_emb_all[fit_idx]
                X_val_emb   = X_emb_all[val_idx]
                X_iv_emb    = X_emb_all[iv_idx]

                if condition == "augmented":
                    X_train_audio_aug, y_train_fold = augment_fn(X_train_audio, y_train_fold)
                    n_orig = len(fit_idx)
                    X_wav_new = X_train_audio_aug[n_orig:]
                    if len(X_wav_new) > 0:
                        logger.info(f"Extracting embeddings for {len(X_wav_new)} aug samples...")
                        X_emb_new = _extract_batch(X_wav_new, SAMPLE_RATE, target_patches=n_patches)
                        X_train_emb = np.concatenate([X_train_emb, X_emb_new], axis=0)
                        y_train_fold = y_train_fold  # already updated by augment_fn

                # Normalize embeddings (fit on train, apply to val)
                # Reshape to (n*patches, 128) so that StandardScaler fits 128 feature dims,
                # not 3712 separate dims — keeps the temporal structure for CNN/LSTM
                from sklearn.preprocessing import StandardScaler
                n_tr, T, d = X_train_emb.shape
                n_va = X_val_emb.shape[0]
                scaler_emb = StandardScaler()
                X_train_emb = scaler_emb.fit_transform(
                    X_train_emb.reshape(n_tr * T, d)
                ).reshape(n_tr, T, d)
                X_val_emb = scaler_emb.transform(
                    X_val_emb.reshape(n_va * T, d)
                ).reshape(n_va, T, d)
                n_iv = X_iv_emb.shape[0]
                X_iv_emb = scaler_emb.transform(
                    X_iv_emb.reshape(n_iv * T, d)
                ).reshape(n_iv, T, d)

                # Prepare input for specific model
                prepare_fn = config["prepare_fn"]
                X_train_input = prepare_fn(X_train_emb)
                X_val_input = prepare_fn(X_val_emb)
                X_iv_input = prepare_fn(X_iv_emb)

                # Build model
                model = config["builder"]()

                # Class weights — applied to both baseline and augmented
                class_weights = compute_balanced_class_weights(y_train_fold)

                # One-hot
                y_train_cat = to_categorical(y_train_fold, NUM_CLASSES)
                y_iv_cat = to_categorical(y_iv_fold, NUM_CLASSES)

                # Callbacks — patience=20 (global default=10 terlalu agresif
                # for a hard 5-class problem with 685 training samples)
                callbacks = get_callbacks(
                    fold, f"{model_name}_{condition}",
                    early_stopping_patience=20,
                )

                # Train
                history = model.fit(
                    X_train_input,
                    y_train_cat,
                    validation_data=(X_iv_input, y_iv_cat),   # inner validation set
                    batch_size=BATCH_SIZE,
                    epochs=EPOCHS,
                    callbacks=callbacks,
                    class_weight=class_weights,
                    verbose=0,
                )
                logger.info(f"Trained {len(history.epoch)} epochs")

                all_histories.append(history.history)

                # Predict
                y_pred = np.argmax(model.predict(X_val_input, verbose=0), axis=1)
                all_y_true.extend(y_val_fold.tolist())
                all_y_pred.extend(y_pred.tolist())

                # Metrics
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
                    f"Fold {fold + 1}: Acc={fold_metrics['accuracy']:.4f}, "
                    f"F1w={fold_metrics['f1_weighted']:.4f}"
                )

                del model
                tf.keras.backend.clear_session()

            # Aggregate the results with result_utils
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
            save_partial_results(all_results, approach_name, timestamp, results_dir=run_dir)

            logger.info(
                f"\n{result_key}: Acc={mean_metrics['accuracy_mean']:.4f}±"
                f"{mean_metrics['accuracy_std']:.4f}, "
                f"F1w={mean_metrics['f1_weighted_mean']:.4f}±"
                f"{mean_metrics['f1_weighted_std']:.4f}"
            )

            # Visualization
            visualize_after_training(all_histories, all_y_true, all_y_pred, result_key)

    # ============================================================
    # 5. COMPARE & SAVE RESULTS
    # ============================================================
    logger.info("\n" + "=" * 60)
    logger.info("E3 RESULT COMPARISON")
    logger.info("=" * 60)

    # Plot the comparison and save the JSON in the same run_dir
    visualize_comparison(
        all_results, list(model_configs.keys()), compare_fn=compare_conditions
    )

    serialize_and_save_results(
        all_results=all_results,
        approach_name=approach_name,
        timestamp=timestamp,
        extra_data={"dataset_stats": dataset_stats,
                    "config": get_config_snapshot(approach_name, n_folds=n_folds, n_repeats=n_repeats)},
        results_dir=run_dir,
    )

    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E3: VGGish MER")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=AUDIO_DIR,
        help="Directory with the audio files (audio/*.mp3)",
    )
    add_cv_args(parser)
    args = parser.parse_args()
    run_e03(args.data_dir, n_folds=args.n_folds, n_repeats=args.n_repeats)