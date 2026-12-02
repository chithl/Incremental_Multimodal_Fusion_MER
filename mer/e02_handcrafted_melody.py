"""
E2: Melodic Features (pyin-based) + CSV Features + ReliefF + SVM

Inspired by Panda et al. CMMR'2013:
  - Best result 64.0% used 9/11 melodic features selected by ReliefF from SA+MA (351-d)
  - We replicate melodic feature extraction with librosa.pyin (Melodia vamp not available)
  - Combine with existing handcrafted CSV features (ZCR, RMS, MFCC+delta, 124-d)
  - Apply ReliefF (scikit-rebate) within each fold — no leakage
  - SVM (RBF, C=5, class_weight=balanced)

Models evaluated:
  SVM_CSV          — 124-d CSV only (baseline)
  SVM_MELODIC      — 36-d melodic features only
  SVM_ALL          — 160-d concat (CSV+melodic), no selection
  SVM_RELIEFF_K20  — ReliefF top-20 from 160-d
  SVM_RELIEFF_K30  — ReliefF top-30 from 160-d
  SVM_RELIEFF_K50  — ReliefF top-50 from 160-d

Install: pip install scikit-rebate
Runtime: ~25-35 min on Kaggle T4 (pyin is the bottleneck, ~0.5-2 s/clip)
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

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from configs.config import (
    get_config_snapshot, AUDIO_DIR, SAMPLE_RATE,
    NUM_CLASSES, N_FOLDS, RANDOM_SEED, RESULTS_DIR,
)
from utils.data_loader import load_audio_dataset, setup_approach_logging, teardown_approach_logging
from utils.result_utils import (
    aggregate_fold_results, build_result_entry,
    serialize_and_save_results, save_partial_results, visualize_after_training, visualize_comparison,
)
from preprocessing.audio_preprocessing import preprocess_single_audio, filter_dataset_by_quality
from feature_extraction.csv_features import extract_features_batch
from feature_extraction.melodic_features import extract_melodic_batch, N_MELODIC_FEATURES
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from utils.cv_utils import make_cv, add_cv_args

logger = logging.getLogger(__name__)
CLASS_NAMES = ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]
SVM_C = 5.0
RELIEFF_N_NEIGHBORS = 10   # 10 neighbors per class — standard ReliefF
MODEL_NAMES = [
    "SVM_CSV", "SVM_MELODIC", "SVM_ALL",
    "SVM_RELIEFF_K20", "SVM_RELIEFF_K30", "SVM_RELIEFF_K50",
]


def _fold_metrics(y_true, y_pred):
    fm = compute_all_metrics(np.array(y_true), np.array(y_pred))
    rd = classification_report(
        y_true, y_pred, output_dict=True,
        labels=[0, 1, 2, 3, 4], target_names=CLASS_NAMES, zero_division=0,
    )
    fm["f1_per_class"] = {c: rd[c]["f1-score"] for c in CLASS_NAMES}
    return fm


def _relieff_indices(X_train: np.ndarray, y_train: np.ndarray, k: int,
                     n_neighbors: int = RELIEFF_N_NEIGHBORS) -> np.ndarray:
    """
    Multiclass ReliefF feature selection using sklearn BallTree.
    No external packages required — works on Python 3.12+.
    Returns indices of top-k features by descending weight.
    """
    from sklearn.neighbors import BallTree

    n, d = X_train.shape
    lo  = X_train.min(axis=0)
    hi  = X_train.max(axis=0)
    rng = np.where(hi > lo, hi - lo, 1.0)
    X_n = (X_train - lo) / rng          # normalize to [0,1] for distances

    classes = np.unique(y_train)
    priors  = np.array([(y_train == c).mean() for c in classes])
    trees, cidx = {}, {}
    for c in classes:
        mask    = y_train == c
        cidx[c] = np.where(mask)[0]
        trees[c] = BallTree(X_n[mask])

    weights = np.zeros(d, dtype=np.float64)

    for i in range(n):
        xi_n   = X_n[i:i+1]
        xi_raw = X_train[i]
        yi     = y_train[i]

        # Nearest hits (same class) — query k+1 and skip self (index 0)
        k_h = min(n_neighbors + 1, len(cidx[yi]))
        _, ih = trees[yi].query(xi_n, k=k_h)
        hit_idx = cidx[yi][ih[0][1:]]   # skip the first (self)
        if len(hit_idx):
            weights -= np.abs(xi_raw - X_train[hit_idx]).mean(axis=0) / rng

        # Nearest misses (other classes)
        p_yi = (y_train == yi).mean()
        for c, prior in zip(classes, priors):
            if c == yi:
                continue
            k_m = min(n_neighbors, len(cidx[c]))
            _, im = trees[c].query(xi_n, k=k_m)
            miss_idx = cidx[c][im[0]]
            weights += (prior / (1.0 - p_yi + 1e-8)) * (
                np.abs(xi_raw - X_train[miss_idx]).mean(axis=0) / rng
            )

    weights /= n
    k = min(k, d)
    return np.argsort(weights)[::-1][:k]


def _svm(C=SVM_C):
    return SVC(
        kernel="rbf", C=C, gamma="scale",
        class_weight="balanced", probability=False, random_state=RANDOM_SEED,
    )


def _run_svm_folds(X_feat, y_labels, folds_list, model_name, k_select=None, n_total_folds=None):
    """
    Run SVM across 5 folds. k_select: apply ReliefF top-k if not None.
    Returns (fold_results, all_y_true, all_y_pred, elapsed_s)
    """
    fold_results, all_y_true, all_y_pred = [], [], []
    t_start = time.time()
    if n_total_folds is None:
        n_total_folds = len(folds_list)

    for fold, (train_idx, val_idx) in enumerate(folds_list):
        logger.info(f"\n--- Fold {fold + 1}/{n_total_folds} ---")
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_feat[train_idx])
        X_va = scaler.transform(X_feat[val_idx])
        y_tr = y_labels[train_idx]
        y_va = y_labels[val_idx]

        if k_select is not None:
            k = min(k_select, X_tr.shape[1])
            top_idx = _relieff_indices(X_tr, y_tr, k=k)
            X_tr = X_tr[:, top_idx]
            X_va = X_va[:, top_idx]
            logger.info(f"ReliefF: {X_feat.shape[1]}-d → {k}-d selected")

        clf = _svm()
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_va)

        all_y_true.extend(y_va.tolist())
        all_y_pred.extend(y_pred.tolist())
        fm = _fold_metrics(y_va, y_pred)
        fold_results.append(fm)
        logger.info(f"Fold {fold + 1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}")

    return fold_results, all_y_true, all_y_pred, time.time() - t_start


def run_e02(audio_dir=AUDIO_DIR, svm_c=SVM_C, n_folds=N_FOLDS, n_repeats=1):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"E2_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E2", run_dir)

    logger.info("=" * 70)
    logger.info("E2: Melodic Features (pyin) + CSV + ReliefF + SVM")
    logger.info("Ref: Panda et al. CMMR'2013 — 9/11 top features are melodic (MA)")
    logger.info(f"SVM C={svm_c} | ReliefF k∈{{20,30,50}} | CV: {n_folds}-fold × {n_repeats}")
    logger.info("=" * 70)

    # ── Load + preprocess ──────────────────────────────────────────
    file_paths, labels = load_audio_dataset(audio_dir)
    file_paths, labels, _ = filter_dataset_by_quality(file_paths, labels)

    X_audio, y_labels = [], []
    for i, (fp, label) in enumerate(zip(file_paths, labels)):
        wav = preprocess_single_audio(fp)
        if wav is not None:
            X_audio.append(wav)
            y_labels.append(label)
        if (i + 1) % 100 == 0:
            logger.info(f"Preprocessed {i + 1}/{len(file_paths)}")

    X_audio  = np.array(X_audio, dtype=np.float32)
    y_labels = np.array(y_labels)
    if y_labels.min() == 1:
        y_labels -= 1

    n    = len(y_labels)
    dist = dict(sorted(Counter(y_labels.tolist()).items()))
    logger.info(f"Dataset: {n} clips | dist={dist}")

    # ── Feature extraction ─────────────────────────────────────────
    logger.info("\n--- Extracting CSV features (124-d) ---")
    t0    = time.time()
    X_csv = extract_features_batch(X_audio, SAMPLE_RATE).astype(np.float32)
    logger.info(f"CSV: {X_csv.shape} in {(time.time() - t0) / 60:.1f} min")

    logger.info("\n--- Extracting melodic features (36-d, librosa.pyin) ---")
    t0         = time.time()
    X_melodic  = extract_melodic_batch(X_audio, SAMPLE_RATE)
    logger.info(f"Melodic: {X_melodic.shape} in {(time.time() - t0) / 60:.1f} min")

    X_all = np.concatenate([X_csv, X_melodic], axis=1)   # (N, 160)
    logger.info(f"Combined: {X_all.shape}")

    dataset_stats = {
        "total_samples": n,
        "class_distribution": {str(k): v for k, v in dist.items()},
        "csv_dim":      int(X_csv.shape[1]),
        "melodic_dim":  int(X_melodic.shape[1]),
        "total_dim":    int(X_all.shape[1]),
    }

    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    folds_list = list(skf.split(X_all, y_labels))
    all_results = {}

    # ── SVM configurations ─────────────────────────────────────────
    # (model_name, feature_matrix, k_select or None)
    configs = [
        ("SVM_CSV",          X_csv,    None),
        ("SVM_MELODIC",      X_melodic, None),
        ("SVM_ALL",          X_all,    None),
        ("SVM_RELIEFF_K20",  X_all,    20),
        ("SVM_RELIEFF_K30",  X_all,    30),
        ("SVM_RELIEFF_K50",  X_all,    50),
    ]

    for model_name, X_feat, k in configs:
        logger.info(
            f"\n{'=' * 60}\nMODEL: {model_name} "
            f"(input={X_feat.shape[1]}-d, k={k})\n{'=' * 60}"
        )
        fold_results, all_y_true, all_y_pred, elapsed = _run_svm_folds(
            X_feat, y_labels, folds_list, model_name, k_select=k,
            n_total_folds=n_total_folds,
        )
        mm = aggregate_fold_results(fold_results)
        all_results[model_name] = build_result_entry(
            model_name, "baseline", fold_results, mm,
            all_y_true, all_y_pred, [], elapsed,
        )
        save_partial_results(all_results, "E2", timestamp, results_dir=run_dir)
        logger.info(
            f"\n{model_name}: Acc={mm['accuracy_mean']:.4f}±{mm['accuracy_std']:.4f} "
            f"| F1w={mm['f1_weighted_mean']:.4f}"
        )
        visualize_after_training([], all_y_true, all_y_pred, model_name)

    visualize_comparison(all_results, MODEL_NAMES)
    serialize_and_save_results(
        all_results=all_results,
        approach_name="E2",
        timestamp=timestamp,
        extra_data={
            "dataset_stats": dataset_stats,
            "config": get_config_snapshot("E2", n_folds=n_folds, n_repeats=n_repeats),
        },
        results_dir=run_dir,
    )
    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E2: Melodic Features + ReliefF + SVM")
    parser.add_argument("--audio_dir", default=AUDIO_DIR)
    parser.add_argument("--svm_c", type=float, default=SVM_C)
    add_cv_args(parser)
    args = parser.parse_args()
    run_e02(audio_dir=args.audio_dir, svm_c=args.svm_c, n_folds=args.n_folds, n_repeats=args.n_repeats)
