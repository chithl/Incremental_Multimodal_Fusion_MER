"""
E8 Runner: Late Feature Fusion (VGGish + Mel + CSV).
Pipeline: same fold split → extract 3 modalities → concatenate → MLP fusion model.

Unlike E7 (softmax ensemble), E8 learns directly from the concatenated features:
    VGGish mean+std (256-d) ++ Mel mean+std (256-d) ++ CSV (124-d) → 636-d → MLP

Usage:
    python e08_feature_fusion.py --data_dir /path/to/mirex/audio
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
    AUDIO_DIR, SAMPLE_RATE,
    MEL_N_MELS, NUM_CLASSES, N_FOLDS, RANDOM_SEED,
    BATCH_SIZE, EPOCHS, RESULTS_DIR,
    VGGISH_EMBEDDING_DIM,
)
from utils.data_loader import load_audio_dataset, setup_approach_logging, teardown_approach_logging
from utils.result_utils import (
    aggregate_fold_results, build_result_entry,
    serialize_and_save_results, visualize_after_training, visualize_comparison,
)
from preprocessing.audio_preprocessing import preprocess_single_audio, filter_dataset_by_quality
from feature_extraction.vggish_extractor import (
    extract_vggish_batch, prepare_for_fc_rich as vggish_fc,
    extract_vggish_embeddings_single,
)
from feature_extraction.mel_spectrogram import (
    extract_mel_batch, normalize_mel_batch, prepare_for_fc as mel_fc,
)
from feature_extraction.csv_features import extract_features_batch, scale_features
from models.fusion_model import build_fusion_model
from training.trainer import get_callbacks, compute_balanced_class_weights
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from sklearn.metrics import classification_report
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, inner_val_split

logger = logging.getLogger(__name__)


def run_e08(audio_dir: str, n_folds=N_FOLDS, n_repeats=1):
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from sklearn.model_selection import StratifiedKFold
    from collections import Counter

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"E8_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E8", run_dir)

    logger.info("=" * 60)
    logger.info("E8: FEATURE FUSION (VGGish + Mel + CSV)")
    logger.info(f"Concat dim: {VGGISH_EMBEDDING_DIM} + {MEL_N_MELS * 2} + CSV_dim")
    logger.info("=" * 60)

    # ── 1. Load & preprocess ──────────────────────────────────
    file_paths, labels = load_audio_dataset(audio_dir)
    file_paths, labels, _ = filter_dataset_by_quality(file_paths, labels)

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
        y_labels -= 1

    dataset_stats = {
        "total_samples": len(y_labels),
        "class_distribution": {str(k): v for k, v in dict(sorted(Counter(y_labels).items())).items()},
    }

    # Detect n_patches for VGGish
    sample_emb = extract_vggish_embeddings_single(X_audio[0], SAMPLE_RATE)
    n_patches = sample_emb.shape[0]
    logger.info(f"VGGish: {n_patches} patches × {VGGISH_EMBEDDING_DIM}-d → {VGGISH_EMBEDDING_DIM*2}-d (mean+std)")

    # ── 2. Pre-extract every modality (once) ─────────────
    logger.info("\nPre-extracting VGGish...")
    X_vgg_all = vggish_fc(extract_vggish_batch(X_audio, SAMPLE_RATE, target_patches=n_patches))
    logger.info("Pre-extracting Mel...")
    X_mel_raw_all = extract_mel_batch(X_audio, SAMPLE_RATE)
    logger.info("Pre-extracting CSV features...")
    X_csv_raw_all = extract_features_batch(X_audio, SAMPLE_RATE)
    logger.info("Pre-extraction done.")

    # ── 3. CV Loop ────────────────────────────────────────────
    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    fold_results = []
    all_y_true, all_y_pred, all_histories = [], [], []
    t_start = time.time()
    fusion_input_dim = None

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_audio, y_labels)):
        logger.info(f"\n--- Fold {fold + 1}/{n_total_folds} ---")

        # seed per fold + validation split INSIDE the training portion
        set_global_seed(RANDOM_SEED + fold)
        fit_idx, iv_idx = inner_val_split(train_idx, y_labels, fold)
        y_tr, y_va = y_labels[fit_idx], y_labels[val_idx]
        y_iv = y_labels[iv_idx]

        from sklearn.preprocessing import StandardScaler

        # Slice pre-extracted features
        sc_vgg = StandardScaler()
        X_tr_vgg = sc_vgg.fit_transform(X_vgg_all[fit_idx])
        X_va_vgg = sc_vgg.transform(X_vgg_all[val_idx])
        X_iv_vgg = sc_vgg.transform(X_vgg_all[iv_idx])

        X_tr_mel_raw, X_va_mel_raw, g_mean, g_std = normalize_mel_batch(
            X_mel_raw_all[fit_idx], X_mel_raw_all[val_idx]
        )
        X_iv_mel_raw = (X_mel_raw_all[iv_idx] - g_mean) / g_std
        X_tr_mel = mel_fc(X_tr_mel_raw)
        X_va_mel = mel_fc(X_va_mel_raw)
        X_iv_mel = mel_fc(X_iv_mel_raw)

        X_tr_csv, X_va_csv, _sc_csv = scale_features(X_csv_raw_all[fit_idx], X_csv_raw_all[val_idx])
        X_iv_csv = _sc_csv.transform(X_csv_raw_all[iv_idx])

        # Concatenate, then normalize the whole fused vector
        X_tr_fused = np.concatenate([X_tr_vgg, X_tr_mel, X_tr_csv], axis=1).astype(np.float32)
        X_va_fused = np.concatenate([X_va_vgg, X_va_mel, X_va_csv], axis=1).astype(np.float32)
        sc_fused = StandardScaler()
        X_tr_fused = sc_fused.fit_transform(X_tr_fused)
        X_va_fused = sc_fused.transform(X_va_fused)
        X_iv_fused = sc_fused.transform(
            np.concatenate([X_iv_vgg, X_iv_mel, X_iv_csv], axis=1).astype(np.float32))

        if fusion_input_dim is None:
            fusion_input_dim = X_tr_fused.shape[1]
            logger.info(f"Fusion input dim: {fusion_input_dim}")

        y_tr_cat = to_categorical(y_tr, NUM_CLASSES)
        y_iv_cat = to_categorical(y_iv, NUM_CLASSES)
        class_weights = compute_balanced_class_weights(y_tr)

        # Build & train fusion model
        model = build_fusion_model(input_dim=fusion_input_dim)
        cbs = get_callbacks(fold, "FusionMLP")

        history = model.fit(
            X_tr_fused, y_tr_cat,
            validation_data=(X_iv_fused, y_iv_cat),   # inner validation set
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
            callbacks=cbs,
            class_weight=class_weights,
            verbose=0,
        )

        probs = model.predict(X_va_fused, verbose=0)
        y_pred = np.argmax(probs, axis=1)

        all_y_true.extend(y_va.tolist())
        all_y_pred.extend(y_pred.tolist())
        all_histories.append(history.history)

        fm = compute_all_metrics(y_va, y_pred)
        report_dict = classification_report(
            y_va, y_pred, output_dict=True,
            labels=[0, 1, 2, 3, 4],
            target_names=["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"],
            zero_division=0,
        )
        fm["f1_per_class"] = {
            "Dynamic":  report_dict["Dynamic"]["f1-score"],
            "Happy":    report_dict["Happy"]["f1-score"],
            "Sad":      report_dict["Sad"]["f1-score"],
            "Relaxing": report_dict["Relaxing"]["f1-score"],
            "Anxious":  report_dict["Anxious"]["f1-score"],
        }
        fold_results.append(fm)
        logger.info(f"Fold {fold + 1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}")

        del model
        tf.keras.backend.clear_session()

    # ── 3. Save ───────────────────────────────────────────────
    training_time_seconds = time.time() - t_start
    mean_metrics = aggregate_fold_results(fold_results)
    all_results = {
        "FusionMLP_baseline": build_result_entry(
            "FusionMLP", "baseline",
            fold_results, mean_metrics,
            all_y_true, all_y_pred,
            all_histories, training_time_seconds,
        )
    }

    logger.info(
        f"\nFusion: Acc={mean_metrics['accuracy_mean']:.4f}±{mean_metrics['accuracy_std']:.4f}, "
        f"F1w={mean_metrics['f1_weighted_mean']:.4f}±{mean_metrics['f1_weighted_std']:.4f}"
    )
    visualize_after_training(all_histories, all_y_true, all_y_pred, "FusionMLP_baseline")
    visualize_comparison(all_results, ["FusionMLP"])

    serialize_and_save_results(
        all_results=all_results,
        approach_name="E8",
        timestamp=timestamp,
        extra_data={
            "dataset_stats": dataset_stats,
            "fusion_input_dim": fusion_input_dim,
            "config": get_config_snapshot("E8", n_folds=n_folds, n_repeats=n_repeats),
        },
        results_dir=run_dir,
    )

    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E8: Feature Fusion MER")
    parser.add_argument("--data_dir", type=str, default=AUDIO_DIR)
    add_cv_args(parser)
    args = parser.parse_args()
    run_e08(args.data_dir, n_folds=args.n_folds, n_repeats=args.n_repeats)
