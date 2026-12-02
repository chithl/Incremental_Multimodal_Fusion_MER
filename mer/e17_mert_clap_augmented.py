"""
E17: CLAP+MERT Late Fusion + Audio Augmentation

Audio augmentation applied BEFORE embedding extraction:
  - Pitch shift (±1/±2 semitones, deterministic seed per clip)
  - Each training clip gets 1 augmented version → 2× training set
  - Validation always uses original audio only (no leakage)

Extraction flow (each model loaded once):
  [X_audio | X_aug_wav] → MERT → [X_mert | X_mert_aug]
  [X_audio | X_aug_wav] → CLAP → [X_clap | X_clap_aug]

Per fold training (SVM_LATEFUSION strategy from E16):
  X_mert_tr = [X_mert[train_idx]; X_mert_aug[train_idx]]
  X_clap_tr = [X_clap[train_idx]; X_clap_aug[train_idx]]
  avg(SVM_CLAP_proba, SVM_MERT_proba) → argmax

Hypothesis: Pitch-shifted audio captures different tonal perspectives; 2× training
  data should reduce variance without disrupting MERT/CLAP embeddings.
"""

import copy
import os
import sys
import argparse
import numpy as np
import logging
import time
from datetime import datetime
from collections import Counter

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from configs.config import (
    get_config_snapshot,
    AUDIO_DIR, SAMPLE_RATE,
    NUM_CLASSES, N_FOLDS, RANDOM_SEED,
    RESULTS_DIR,
    MERT_LAYER, MERT_BATCH_SIZE,
)
from utils.data_loader import load_audio_dataset, setup_approach_logging, teardown_approach_logging
from utils.result_utils import (
    aggregate_fold_results, build_result_entry,
    serialize_and_save_results, save_partial_results, visualize_after_training, visualize_comparison,
)
from preprocessing.audio_preprocessing import preprocess_single_audio, filter_dataset_by_quality
from preprocessing.augmentation import augment_single_audio
from feature_extraction.mert_extractor import extract_mert_batch, release_mert
from feature_extraction.clap_extractor import extract_clap_batch, release_clap, CLAP_PRIMARY
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from utils.cv_utils import make_cv, add_cv_args

logger = logging.getLogger(__name__)

CLAP_BATCH_SIZE = 16
CLASS_NAMES = ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]
AUG_SEED_BASE = RANDOM_SEED + 10000


def _fold_metrics(y_true, y_pred):
    fm = compute_all_metrics(y_true, y_pred)
    rd = classification_report(
        y_true, y_pred, output_dict=True,
        labels=[0, 1, 2, 3, 4], target_names=CLASS_NAMES, zero_division=0,
    )
    fm["f1_per_class"] = {c: rd[c]["f1-score"] for c in CLASS_NAMES}
    return fm


def _make_aug_wavs(X_audio, technique="pitch"):
    """
    Generate one augmented waveform per clip with deterministic seeds.
    technique: "pitch" | "noise" | "stretch"
    """
    n = len(X_audio)
    X_aug = np.zeros_like(X_audio)
    for i in range(n):
        np.random.seed(AUG_SEED_BASE + i)
        results = augment_single_audio(X_audio[i], techniques=[technique])
        X_aug[i] = results[0][0]
        if (i + 1) % 200 == 0:
            logger.info(f"  Augmented {i+1}/{n}")
    return X_aug


def run_e17(
    audio_dir=AUDIO_DIR,
    clap_model=CLAP_PRIMARY,
    mert_layer=None,
    svm_c=5.0,
    aug_technique="pitch",
    n_folds=N_FOLDS,
    n_repeats=1,
):
    from sklearn.model_selection import StratifiedKFold

    effective_layer = MERT_LAYER if mert_layer is None else mert_layer

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"E17_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E17", run_dir)

    logger.info("=" * 60)
    logger.info("E17: CLAP+MERT Late Fusion + Audio Augmentation")
    logger.info(f"CLAP: {clap_model} | MERT layer: {effective_layer}")
    logger.info(f"Augmentation: {aug_technique} (deterministic seeds) | SVM C={svm_c}")
    logger.info("=" * 60)

    # ── 1. Load and preprocess audio ─────────────────────────────
    file_paths, labels = load_audio_dataset(audio_dir)
    file_paths, labels, _ = filter_dataset_by_quality(file_paths, labels)

    X_audio, y_labels = [], []
    for i, (fp, label) in enumerate(zip(file_paths, labels)):
        wav = preprocess_single_audio(fp)
        if wav is not None:
            X_audio.append(wav)
            y_labels.append(label)
        if (i + 1) % 100 == 0:
            logger.info(f"Preprocessed {i+1}/{len(file_paths)}")

    X_audio = np.array(X_audio, dtype=np.float32)
    y_labels = np.array(y_labels)
    if y_labels.min() == 1:
        y_labels -= 1

    n_samples = len(y_labels)
    logger.info(f"Dataset: {n_samples} samples, dist={dict(sorted(Counter(y_labels).items()))}")

    # ── 2. Generate augmented waveforms ──────────────────────────
    logger.info(f"\nGenerating augmented waveforms ({aug_technique}, {n_samples} clips)...")
    t0 = time.time()
    X_aug_wav = _make_aug_wavs(X_audio, technique=aug_technique)
    logger.info(f"Augmentation done in {(time.time()-t0)/60:.1f} min")

    # Combined: [original | augmented] — original at [:n], augmented at [n:]
    X_combined_wav = np.vstack([X_audio, X_aug_wav])  # [2N, T]
    del X_aug_wav  # free memory

    # ── 3. MERT embeddings for original + augmented ───────────────
    logger.info(f"\nExtracting MERT for {len(X_combined_wav)} clips (original + augmented)...")
    t0 = time.time()
    X_mert_all = extract_mert_batch(
        X_combined_wav, sr=SAMPLE_RATE, layer=effective_layer, batch_size=MERT_BATCH_SIZE
    )
    logger.info(f"MERT done: {X_mert_all.shape} in {(time.time()-t0)/60:.1f} min")
    release_mert()

    X_mert = X_mert_all[:n_samples]       # [N, 1024] original
    X_mert_aug = X_mert_all[n_samples:]   # [N, 1024] augmented
    del X_mert_all

    # ── 4. CLAP embeddings for original + augmented ───────────────
    logger.info(f"\nExtracting CLAP for {len(X_combined_wav)} clips (original + augmented)...")
    t0 = time.time()
    X_clap_all = extract_clap_batch(
        X_combined_wav, sr=SAMPLE_RATE, batch_size=CLAP_BATCH_SIZE, model_name=clap_model
    )
    logger.info(f"CLAP done: {X_clap_all.shape} in {(time.time()-t0)/60:.1f} min")
    release_clap()

    X_clap = X_clap_all[:n_samples]       # [N, 512] original
    X_clap_aug = X_clap_all[n_samples:]   # [N, 512] augmented
    del X_clap_all, X_combined_wav, X_audio  # free all waveform memory

    dataset_stats = {
        "total_samples": n_samples,
        "class_distribution": {str(k): v for k, v in dict(sorted(Counter(y_labels).items())).items()},
        "clap_dim": int(X_clap.shape[1]),
        "mert_dim": int(X_mert.shape[1]),
        "aug_technique": aug_technique,
        "clap_model": clap_model,
        "mert_layer": str(effective_layer),
    }

    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    folds_list = list(skf.split(X_mert, y_labels))
    all_results = {}

    svm_proto = SVC(
        kernel="rbf", C=svm_c, gamma="scale",
        class_weight="balanced", probability=True, random_state=RANDOM_SEED,
    )

    # ── 5. SVM_LATEFUSION baseline (no aug, reproduces E16) ──────
    logger.info(f"\n{'='*60}\nMODEL: SVM_LATEFUSION (baseline, no aug)\n{'='*60}")
    fold_results, all_y_true, all_y_pred = [], [], []
    t_start = time.time()
    for fold, (train_idx, val_idx) in enumerate(folds_list):
        logger.info(f"\n--- Fold {fold+1}/{n_total_folds} ---")

        sc_c = StandardScaler()
        X_clap_tr = sc_c.fit_transform(X_clap[train_idx])
        X_clap_va = sc_c.transform(X_clap[val_idx])
        svm_c_clf = copy.deepcopy(svm_proto)
        svm_c_clf.fit(X_clap_tr, y_labels[train_idx])
        p_clap = svm_c_clf.predict_proba(X_clap_va)

        sc_m = StandardScaler()
        X_mert_tr = sc_m.fit_transform(X_mert[train_idx])
        X_mert_va = sc_m.transform(X_mert[val_idx])
        svm_m_clf = copy.deepcopy(svm_proto)
        svm_m_clf.fit(X_mert_tr, y_labels[train_idx])
        p_mert = svm_m_clf.predict_proba(X_mert_va)

        y_pred = ((p_clap + p_mert) / 2.0).argmax(axis=1)
        all_y_true.extend(y_labels[val_idx].tolist())
        all_y_pred.extend(y_pred.tolist())
        fm = _fold_metrics(y_labels[val_idx], y_pred)
        fold_results.append(fm)
        logger.info(f"Fold {fold+1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}")

    mm = aggregate_fold_results(fold_results)
    all_results["SVM_LATEFUSION"] = build_result_entry(
        "SVM_LATEFUSION", "latefusion", fold_results, mm,
        all_y_true, all_y_pred, [], time.time() - t_start,
    )
    save_partial_results(all_results, "E17", timestamp, results_dir=run_dir)
    logger.info(
        f"\nSVM_LATEFUSION (no aug): Acc={mm['accuracy_mean']:.4f}+-{mm['accuracy_std']:.4f} "
        f"| F1w={mm['f1_weighted_mean']:.4f}"
    )
    visualize_after_training([], all_y_true, all_y_pred, "SVM_LATEFUSION")

    # ── 6. SVM_LATEFUSION_AUG (augmented training) ───────────────
    logger.info(f"\n{'='*60}\nMODEL: SVM_LATEFUSION_AUG (2× train via {aug_technique})\n{'='*60}")
    fold_results, all_y_true, all_y_pred = [], [], []
    t_start = time.time()
    for fold, (train_idx, val_idx) in enumerate(folds_list):
        logger.info(f"\n--- Fold {fold+1}/{n_total_folds} ---")

        # Augmented training: original[train_idx] + augmented[train_idx]
        y_tr = np.concatenate([y_labels[train_idx], y_labels[train_idx]])

        X_clap_tr_raw = np.vstack([X_clap[train_idx], X_clap_aug[train_idx]])
        sc_c = StandardScaler()
        X_clap_tr_s = sc_c.fit_transform(X_clap_tr_raw)
        X_clap_va_s = sc_c.transform(X_clap[val_idx])
        svm_c_clf = copy.deepcopy(svm_proto)
        svm_c_clf.fit(X_clap_tr_s, y_tr)
        p_clap = svm_c_clf.predict_proba(X_clap_va_s)

        X_mert_tr_raw = np.vstack([X_mert[train_idx], X_mert_aug[train_idx]])
        sc_m = StandardScaler()
        X_mert_tr_s = sc_m.fit_transform(X_mert_tr_raw)
        X_mert_va_s = sc_m.transform(X_mert[val_idx])
        svm_m_clf = copy.deepcopy(svm_proto)
        svm_m_clf.fit(X_mert_tr_s, y_tr)
        p_mert = svm_m_clf.predict_proba(X_mert_va_s)

        y_pred = ((p_clap + p_mert) / 2.0).argmax(axis=1)
        all_y_true.extend(y_labels[val_idx].tolist())
        all_y_pred.extend(y_pred.tolist())
        fm = _fold_metrics(y_labels[val_idx], y_pred)
        fold_results.append(fm)
        logger.info(
            f"Fold {fold+1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f} "
            f"(train: {len(train_idx)}→{len(y_tr)})"
        )

    mm = aggregate_fold_results(fold_results)
    all_results["SVM_LATEFUSION_AUG"] = build_result_entry(
        "SVM_LATEFUSION_AUG", "latefusion_aug", fold_results, mm,
        all_y_true, all_y_pred, [], time.time() - t_start,
    )
    save_partial_results(all_results, "E17", timestamp, results_dir=run_dir)
    logger.info(
        f"\nSVM_LATEFUSION_AUG ({aug_technique}): "
        f"Acc={mm['accuracy_mean']:.4f}+-{mm['accuracy_std']:.4f} "
        f"| F1w={mm['f1_weighted_mean']:.4f}"
    )
    visualize_after_training([], all_y_true, all_y_pred, "SVM_LATEFUSION_AUG")

    # ── 7. SVM_CONCAT_AUG (feature concat 1536-d + aug) ──────────
    logger.info(f"\n{'='*60}\nMODEL: SVM_CONCAT_AUG (1536-d concat + {aug_technique})\n{'='*60}")
    X_concat = np.concatenate([X_clap, X_mert], axis=1)           # [N, 1536] original
    X_concat_aug = np.concatenate([X_clap_aug, X_mert_aug], axis=1)  # [N, 1536] augmented

    svm_concat_proto = SVC(
        kernel="rbf", C=svm_c, gamma="scale",
        class_weight="balanced", probability=False, random_state=RANDOM_SEED,
    )
    fold_results, all_y_true, all_y_pred = [], [], []
    t_start = time.time()
    for fold, (train_idx, val_idx) in enumerate(folds_list):
        logger.info(f"\n--- Fold {fold+1}/{n_total_folds} ---")
        X_tr = np.vstack([X_concat[train_idx], X_concat_aug[train_idx]])
        y_tr = np.concatenate([y_labels[train_idx], y_labels[train_idx]])
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_concat[val_idx])
        clf = copy.deepcopy(svm_concat_proto)
        clf.fit(X_tr_s, y_tr)
        y_pred = clf.predict(X_va_s)
        all_y_true.extend(y_labels[val_idx].tolist())
        all_y_pred.extend(y_pred.tolist())
        fm = _fold_metrics(y_labels[val_idx], y_pred)
        fold_results.append(fm)
        logger.info(f"Fold {fold+1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}")

    mm = aggregate_fold_results(fold_results)
    all_results["SVM_CONCAT_AUG"] = build_result_entry(
        "SVM_CONCAT_AUG", "concat_aug", fold_results, mm,
        all_y_true, all_y_pred, [], time.time() - t_start,
    )
    save_partial_results(all_results, "E17", timestamp, results_dir=run_dir)
    logger.info(
        f"\nSVM_CONCAT_AUG: Acc={mm['accuracy_mean']:.4f}+-{mm['accuracy_std']:.4f} "
        f"| F1w={mm['f1_weighted_mean']:.4f}"
    )
    visualize_after_training([], all_y_true, all_y_pred, "SVM_CONCAT_AUG")

    all_model_names = ["SVM_LATEFUSION", "SVM_LATEFUSION_AUG", "SVM_CONCAT_AUG"]
    visualize_comparison(all_results, all_model_names)

    serialize_and_save_results(
        all_results=all_results,
        approach_name="E17",
        timestamp=timestamp,
        extra_data={
            "dataset_stats": dataset_stats,
            "config": get_config_snapshot("E17", n_folds=n_folds, n_repeats=n_repeats),
        },
        results_dir=run_dir,
    )
    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E17: CLAP+MERT Late Fusion + Audio Augmentation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python e17_mert_clap_augmented.py
  python e17_mert_clap_augmented.py --aug_technique noise
  python e17_mert_clap_augmented.py --aug_technique pitch --svm_c 10
        """,
    )
    parser.add_argument("--audio_dir", default=AUDIO_DIR)
    parser.add_argument("--svm_c", type=float, default=5.0)
    parser.add_argument(
        "--aug_technique", default="pitch",
        choices=["pitch", "noise", "stretch"],
        help="Augmentation technique (default: pitch)",
    )
    add_cv_args(parser)
    args = parser.parse_args()
    run_e17(
        audio_dir=args.audio_dir,
        svm_c=args.svm_c,
        aug_technique=args.aug_technique,
        n_folds=args.n_folds,
        n_repeats=args.n_repeats,
)
