"""
E7 Runner: Ensemble (VGGish + Mel + CSV).
Pipeline: same fold split → train 3 FC models → weighted average of the softmax outputs → 5 classes.
Evaluation: Stratified 5-Fold CV, Baseline condition.

Default (ENSEMBLE_WEIGHT_BY_PERFORMANCE=False): equal ensemble weights (safe, no leakage).
Diagnostic variant (ENSEMBLE_WEIGHT_BY_PERFORMANCE=True): weight = squared F1-macro of each model on the
inner validation split of the fold (not used in the paper).
The True variant is not used for the main results; it is kept only for diagnostic comparison.
No data augmentation (the ensemble already reduces variance).

Usage:
    python e07_decision_ensemble.py --data_dir /path/to/mirex/audio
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
    ENSEMBLE_WEIGHT_BY_PERFORMANCE,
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
from models.fc_model import build_fc_model
from training.trainer import get_callbacks, compute_balanced_class_weights
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from sklearn.metrics import f1_score, classification_report
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, inner_val_split

logger = logging.getLogger(__name__)


def run_e07(audio_dir: str, n_folds=N_FOLDS, n_repeats=1):
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from sklearn.model_selection import StratifiedKFold
    from collections import Counter

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"E7_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E7", run_dir)

    logger.info("=" * 60)
    logger.info("E7: ENSEMBLE (VGGish + Mel + CSV)")
    logger.info(f"Weight by performance: {ENSEMBLE_WEIGHT_BY_PERFORMANCE}")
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

    # Determine n_patches from 1 sample (used for the VGGish input_dim)
    sample_emb = extract_vggish_embeddings_single(X_audio[0], SAMPLE_RATE)
    n_patches = sample_emb.shape[0]
    # mean + std pooling → 2× feature dim (256-d instead of 128-d)
    vggish_dim = sample_emb.shape[1] * 2
    logger.info(f"VGGish: {n_patches} patches × {sample_emb.shape[1]}-d → {vggish_dim}-d (mean+std)")

    # ── 2. Pre-extract every modality (once) ─────────────
    from sklearn.preprocessing import StandardScaler as _SS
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

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_audio, y_labels)):
        logger.info(f"\n--- Fold {fold + 1}/{n_total_folds} ---")

        # seed per fold + validation split INSIDE the training portion
        set_global_seed(RANDOM_SEED + fold)
        fit_idx, iv_idx = inner_val_split(train_idx, y_labels, fold)
        y_tr, y_va = y_labels[fit_idx], y_labels[val_idx]
        y_iv = y_labels[iv_idx]

        from sklearn.preprocessing import StandardScaler

        # Slice pre-extracted features
        X_tr_vgg_raw = X_vgg_all[fit_idx]
        X_va_vgg_raw = X_vgg_all[val_idx]
        sc_vgg = StandardScaler()
        X_tr_vgg = sc_vgg.fit_transform(X_tr_vgg_raw)
        X_va_vgg = sc_vgg.transform(X_va_vgg_raw)
        X_iv_vgg = sc_vgg.transform(X_vgg_all[iv_idx])

        X_tr_mel_raw = X_mel_raw_all[fit_idx]
        X_va_mel_raw = X_mel_raw_all[val_idx]
        X_tr_mel_raw, X_va_mel_raw, g_mean, g_std = normalize_mel_batch(X_tr_mel_raw, X_va_mel_raw)
        X_tr_mel = mel_fc(X_tr_mel_raw)
        X_va_mel = mel_fc(X_va_mel_raw)
        X_iv_mel = mel_fc((X_mel_raw_all[iv_idx] - g_mean) / g_std)

        X_tr_csv_raw = X_csv_raw_all[fit_idx]
        X_va_csv_raw = X_csv_raw_all[val_idx]
        X_tr_csv, X_va_csv, _sc_csv = scale_features(X_tr_csv_raw, X_va_csv_raw)
        X_iv_csv = _sc_csv.transform(X_csv_raw_all[iv_idx])

        # each element: (name, X_fit, X_test, dim, X_inner_val)
        modalities = [
            ("VGGish", X_tr_vgg, X_va_vgg, vggish_dim, X_iv_vgg),
            ("Mel",    X_tr_mel, X_va_mel, MEL_N_MELS * 2, X_iv_mel),
            ("CSV",    X_tr_csv, X_va_csv, X_tr_csv.shape[1], X_iv_csv),
        ]

        y_tr_cat = to_categorical(y_tr, NUM_CLASSES)
        y_iv_cat = to_categorical(y_iv, NUM_CLASSES)
        class_weights = compute_balanced_class_weights(y_tr)

        # ── Train base models, collect softmax probabilities ──
        val_probs = []   # softmax outputs per model, shape (n_val, 5)
        val_f1s = []     # per-model F1 on the inner validation split (used for weighting)
        fold_mod_histories = {}  # per-modality history for this fold

        for mod_name, X_tr_m, X_va_m, input_dim, X_iv_m in modalities:
            logger.info(f"Training FC_{mod_name}...")
            model = build_fc_model(input_dim=input_dim)
            cbs = get_callbacks(fold, f"Ensemble_FC_{mod_name}")

            hist = model.fit(
                X_tr_m, y_tr_cat,
                validation_data=(X_iv_m, y_iv_cat),   # inner validation set
                batch_size=BATCH_SIZE,
                epochs=EPOCHS,
                callbacks=cbs,
                class_weight=class_weights,
                verbose=0,
            )
            fold_mod_histories[mod_name] = hist.history

            probs = model.predict(X_va_m, verbose=0)  # (n_val, 5)
            val_probs.append(probs)

            # The F1 used for the weights (when ENSEMBLE_WEIGHT_BY_PERFORMANCE=True) is computed on the inner
            # validation split, not on the test fold. The paper uses the default flag False (equal weights).
            preds_iv = np.argmax(model.predict(X_iv_m, verbose=0), axis=1)
            f1 = f1_score(y_iv, preds_iv, average="macro", zero_division=0)
            val_f1s.append(f1)
            logger.info(f"  {mod_name}: inner-val F1-macro={f1:.4f}")

            del model
            tf.keras.backend.clear_session()

        all_histories.append(fold_mod_histories)

        # ── Ensemble: weighted average ────────────────────────
        if ENSEMBLE_WEIGHT_BY_PERFORMANCE:
            # F1² instead of linear F1: separates strong and weak models more sharply
            # Example F1=[0.5, 0.3, 0.4] → linear=[0.42,0.25,0.33] vs squared=[0.49,0.18,0.33]
            weights = np.array(val_f1s) ** 2
            weights = weights / (weights.sum() + 1e-8)
        else:
            weights = np.ones(len(val_probs)) / len(val_probs)

        logger.info(f"Ensemble weights: {dict(zip([m for m, *_ in modalities], weights.round(3)))}")

        ensemble_probs = sum(w * p for w, p in zip(weights, val_probs))
        y_pred = np.argmax(ensemble_probs, axis=1)

        all_y_true.extend(y_va.tolist())
        all_y_pred.extend(y_pred.tolist())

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
        fm["per_modality_f1"] = dict(zip([m for m, *_ in modalities], [float(f) for f in val_f1s]))
        fm["ensemble_weights"] = dict(zip([m for m, *_ in modalities], weights.tolist()))

        fold_results.append(fm)
        logger.info(f"Fold {fold + 1} Ensemble: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}")

    # ── 3. Aggregate & Save ───────────────────────────────────
    training_time_seconds = time.time() - t_start
    mean_metrics = aggregate_fold_results(fold_results)
    # Per-modality histories for VGGish (the main modality) to plot the learning curve
    vggish_histories = [fold_h.get("VGGish", {}) for fold_h in all_histories]

    all_results = {
        "Ensemble_baseline": build_result_entry(
            "Ensemble", "baseline",
            fold_results, mean_metrics,
            all_y_true, all_y_pred,
            vggish_histories, training_time_seconds,
        )
    }

    logger.info(
        f"\nEnsemble: Acc={mean_metrics['accuracy_mean']:.4f}±{mean_metrics['accuracy_std']:.4f}, "
        f"F1w={mean_metrics['f1_weighted_mean']:.4f}±{mean_metrics['f1_weighted_std']:.4f}"
    )

    # Log the per-modality comparison
    for mod_name in ["VGGish", "Mel", "CSV"]:
        mod_f1s = [fold_h[mod_name]["val_accuracy"][-1] for fold_h in all_histories if mod_name in fold_h]
        if mod_f1s:
            logger.info(f"  {mod_name} best val_acc per fold: {[f'{v:.3f}' for v in mod_f1s]}")

    visualize_after_training(vggish_histories, all_y_true, all_y_pred, "Ensemble_baseline")
    visualize_comparison(all_results, ["Ensemble"])

    serialize_and_save_results(
        all_results=all_results,
        approach_name="E7",
        timestamp=timestamp,
        extra_data={"dataset_stats": dataset_stats, "config": get_config_snapshot("E7", n_folds=n_folds, n_repeats=n_repeats)},
        results_dir=run_dir,
    )

    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E7: Ensemble MER")
    parser.add_argument("--data_dir", type=str, default=AUDIO_DIR)
    add_cv_args(parser)
    args = parser.parse_args()
    run_e07(args.data_dir, n_folds=args.n_folds, n_repeats=args.n_repeats)
