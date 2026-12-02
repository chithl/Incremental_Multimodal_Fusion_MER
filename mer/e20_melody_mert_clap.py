"""
E20: Melodic Features + MERT + CLAP Late Fusion

Inspired by Panda et al. CMMR'2013 complementary fusion:
  - SA (spectral/rhythmic) ≈ modelled by MERT-1024d + CLAP-512d embeddings
  - MA (melodic/vibrato)   ≈ modelled by pyin-based melodic features (36-d)
  - Hypothesis: melodic pitch/vibrato features are COMPLEMENTARY to neural embeddings
    (MERT/CLAP ↔ arousal/timbre; melodic ↔ valence/pitch emotion)

Models (Stratified 5-Fold CV):
  SVM_MELODIC       — 36-d melodic features, SVM (no ReliefF — full feature set)
  SVM_MERT          — MERT-v1-330M 1024-d frozen, SVM
  SVM_CLAP          — CLAP 512-d frozen, SVM
  SVM_AUDIO         — MERT+CLAP concat 1536-d, SVM
  LATE_FUSION_2WAY  — avg(p_melodic, p_mert)
  LATE_FUSION_3WAY  — avg(p_melodic, p_mert, p_clap)
  WEIGHTED_FUSION   — α*p_audio + (1-α)*p_melodic, α grid-searched on val set per fold
                      (α tuned on val → slight optimism, reports upper bound)

Runtime: ~55-65 min on Kaggle T4 (pyin ~15 min + MERT ~20 min + CLAP ~20 min)
"""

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
    MERT_LAYER, MERT_BATCH_SIZE,
)
from utils.data_loader import load_audio_dataset, setup_approach_logging, teardown_approach_logging
from utils.result_utils import (
    aggregate_fold_results, build_result_entry,
    serialize_and_save_results, save_partial_results, visualize_after_training, visualize_comparison,
)
from preprocessing.audio_preprocessing import preprocess_single_audio, filter_dataset_by_quality
from feature_extraction.melodic_features import extract_melodic_batch
from feature_extraction.mert_extractor import extract_mert_batch, release_mert
from feature_extraction.clap_extractor import extract_clap_batch, release_clap, CLAP_PRIMARY
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, select_alpha_inner

logger = logging.getLogger(__name__)
CLASS_NAMES   = ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]
SVM_C         = 5.0
CLAP_BATCH    = 16
MODEL_NAMES   = [
    "SVM_MELODIC", "SVM_MERT", "SVM_CLAP", "SVM_AUDIO",
    "LATE_FUSION_2WAY", "LATE_FUSION_3WAY", "WEIGHTED_FUSION",
]


def _fold_metrics(y_true, y_pred):
    fm = compute_all_metrics(np.array(y_true), np.array(y_pred))
    rd = classification_report(
        y_true, y_pred, output_dict=True,
        labels=[0, 1, 2, 3, 4], target_names=CLASS_NAMES, zero_division=0,
    )
    fm["f1_per_class"] = {c: rd[c]["f1-score"] for c in CLASS_NAMES}
    return fm


def _svm(C=SVM_C, proba=True):
    return SVC(
        kernel="rbf", C=C, gamma="scale",
        class_weight="balanced",
        probability=proba,
        random_state=RANDOM_SEED,
    )


# α of weighted fusion is selected on the inner validation split: utils/repro.select_alpha_inner

def run_e20(
    audio_dir=AUDIO_DIR,
    clap_model=CLAP_PRIMARY,
    mert_layer=None,
    svm_c=SVM_C,
    n_folds=N_FOLDS,
    n_repeats=1,
):
    effective_layer = MERT_LAYER if mert_layer is None else mert_layer

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir   = os.path.join(RESULTS_DIR, f"E20_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E20", run_dir)

    logger.info("=" * 70)
    logger.info("E20: Melodic Features + MERT + CLAP Late Fusion")
    logger.info("Ref: Panda CMMR'2013 SA+MA+MIDI multimodal 64.0%")
    logger.info(f"MERT layer: {effective_layer} | CLAP: {clap_model} | SVM C={svm_c}")
    logger.info(f"CV: {n_folds}-fold × {n_repeats}")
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
    logger.info("\n--- Extracting melodic features (36-d, pyin) ---")
    t0         = time.time()
    X_melodic  = extract_melodic_batch(X_audio, SAMPLE_RATE)
    logger.info(f"Melodic: {X_melodic.shape} in {(time.time() - t0) / 60:.1f} min")

    logger.info("\n--- Extracting MERT embeddings (1024-d) ---")
    t0     = time.time()
    X_mert = extract_mert_batch(
        X_audio, sr=SAMPLE_RATE, layer=effective_layer, batch_size=MERT_BATCH_SIZE,
    )
    logger.info(f"MERT: {X_mert.shape} in {(time.time() - t0) / 60:.1f} min")
    release_mert()

    logger.info("\n--- Extracting CLAP embeddings (512-d) ---")
    t0     = time.time()
    X_clap = extract_clap_batch(
        X_audio, sr=SAMPLE_RATE, batch_size=CLAP_BATCH, model_name=clap_model,
    )
    logger.info(f"CLAP: {X_clap.shape} in {(time.time() - t0) / 60:.1f} min")
    release_clap()

    X_audio_concat = np.concatenate([X_mert, X_clap], axis=1)   # 1536-d

    dataset_stats = {
        "total_samples":  n,
        "class_distribution": {str(k): v for k, v in dist.items()},
        "melodic_dim":    int(X_melodic.shape[1]),
        "mert_dim":       int(X_mert.shape[1]),
        "clap_dim":       int(X_clap.shape[1]),
        "audio_concat_d": int(X_audio_concat.shape[1]),
        "clap_model":     clap_model,
        "mert_layer":     str(effective_layer),
    }

    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    folds_list = list(skf.split(X_mert, y_labels))
    all_results = {}

    fold_results_all = {m: [] for m in MODEL_NAMES}
    all_y_true_all   = {m: [] for m in MODEL_NAMES}
    all_y_pred_all   = {m: [] for m in MODEL_NAMES}
    alpha_per_fold   = []
    alpha_iv_acc, alpha_iv_n = [], []  # accuracy and size of the inner validation split during the α search
    t_start = time.time()

    for fold, (train_idx, val_idx) in enumerate(folds_list):
        logger.info(f"\n{'=' * 55}\n--- Fold {fold + 1}/{n_total_folds} ---\n{'=' * 55}")
        y_tr = y_labels[train_idx]
        y_va = y_labels[val_idx]

        # SVM_MELODIC ──────────────────────────────────────────────
        sc_mel = StandardScaler()
        X_mel_tr = sc_mel.fit_transform(X_melodic[train_idx])
        X_mel_va = sc_mel.transform(X_melodic[val_idx])
        svm_mel = _svm(svm_c, proba=True)
        svm_mel.fit(X_mel_tr, y_tr)
        proba_mel  = svm_mel.predict_proba(X_mel_va)
        y_pred_mel = proba_mel.argmax(axis=1)

        # SVM_MERT ─────────────────────────────────────────────────
        sc_mert = StandardScaler()
        X_mert_tr = sc_mert.fit_transform(X_mert[train_idx])
        X_mert_va = sc_mert.transform(X_mert[val_idx])
        svm_mert = _svm(svm_c, proba=True)
        svm_mert.fit(X_mert_tr, y_tr)
        proba_mert  = svm_mert.predict_proba(X_mert_va)
        y_pred_mert = proba_mert.argmax(axis=1)

        # SVM_CLAP ─────────────────────────────────────────────────
        sc_clap = StandardScaler()
        X_clap_tr = sc_clap.fit_transform(X_clap[train_idx])
        X_clap_va = sc_clap.transform(X_clap[val_idx])
        svm_clap = _svm(svm_c, proba=True)
        svm_clap.fit(X_clap_tr, y_tr)
        proba_clap  = svm_clap.predict_proba(X_clap_va)
        y_pred_clap = proba_clap.argmax(axis=1)

        # SVM_AUDIO (concat 1536-d, no proba needed) ───────────────
        sc_aud = StandardScaler()
        X_aud_tr = sc_aud.fit_transform(X_audio_concat[train_idx])
        X_aud_va = sc_aud.transform(X_audio_concat[val_idx])
        svm_aud = _svm(svm_c, proba=False)
        svm_aud.fit(X_aud_tr, y_tr)
        y_pred_aud = svm_aud.predict(X_aud_va)

        # LATE_FUSION_2WAY: avg(p_mel, p_mert) ────────────────────
        proba_2way  = (proba_mel + proba_mert) / 2.0
        y_pred_2way = proba_2way.argmax(axis=1)

        # LATE_FUSION_3WAY: avg(p_mel, p_mert, p_clap) ────────────
        proba_3way  = (proba_mel + proba_mert + proba_clap) / 3.0
        y_pred_3way = proba_3way.argmax(axis=1)

        # WEIGHTED_FUSION: α*p_audio + (1-α)*p_mel ─────────────────
        proba_audio_avg  = (proba_mert + proba_clap) / 2.0
        # α searched on the inner validation split of the training portion, not on the test fold
        set_global_seed(RANDOM_SEED + fold)
        best_a, best_acc, _n_iv = select_alpha_inner(
            [X_mert, X_clap], [X_melodic], y_labels, train_idx, fold,
            lambda: _svm(svm_c, proba=True))
        proba_wf         = best_a * proba_audio_avg + (1.0 - best_a) * proba_mel
        y_pred_wf        = proba_wf.argmax(axis=1)
        alpha_per_fold.append(best_a)
        alpha_iv_acc.append(best_acc)
        alpha_iv_n.append(_n_iv)
        logger.info(f"  WEIGHTED_FUSION best α={best_a:.2f} (val_acc={best_acc:.4f})")

        # Accumulate ───────────────────────────────────────────────
        preds = {
            "SVM_MELODIC":      y_pred_mel,
            "SVM_MERT":         y_pred_mert,
            "SVM_CLAP":         y_pred_clap,
            "SVM_AUDIO":        y_pred_aud,
            "LATE_FUSION_2WAY": y_pred_2way,
            "LATE_FUSION_3WAY": y_pred_3way,
            "WEIGHTED_FUSION":  y_pred_wf,
        }
        for mname, y_pred in preds.items():
            all_y_true_all[mname].extend(y_va.tolist())
            all_y_pred_all[mname].extend(y_pred.tolist())
            fm = _fold_metrics(y_va, y_pred)
            fold_results_all[mname].append(fm)
            logger.info(
                f"  {mname}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}"
            )

    elapsed = time.time() - t_start
    logger.info(f"\nTotal elapsed: {elapsed / 60:.1f} min")
    logger.info(f"WEIGHTED_FUSION α per fold: {[f'{a:.2f}' for a in alpha_per_fold]}")

    # ── Aggregate + save ───────────────────────────────────────────
    for mname in MODEL_NAMES:
        mm = aggregate_fold_results(fold_results_all[mname])
        all_results[mname] = build_result_entry(
            mname, "fusion", fold_results_all[mname], mm,
            all_y_true_all[mname], all_y_pred_all[mname], [], elapsed / len(MODEL_NAMES),
        )
        save_partial_results(all_results, "E20", timestamp, results_dir=run_dir)
        logger.info(
            f"\n{mname}: Acc={mm['accuracy_mean']:.4f}±{mm['accuracy_std']:.4f} "
            f"| F1w={mm['f1_weighted_mean']:.4f}"
        )
        visualize_after_training([], all_y_true_all[mname], all_y_pred_all[mname], mname)

    dataset_stats["alpha_per_fold"] = alpha_per_fold
    dataset_stats["alpha_inner_val_acc_per_fold"] = alpha_iv_acc
    dataset_stats["alpha_inner_val_n_per_fold"] = alpha_iv_n

    visualize_comparison(all_results, MODEL_NAMES)
    serialize_and_save_results(
        all_results=all_results,
        approach_name="E20",
        timestamp=timestamp,
        extra_data={
            "dataset_stats": dataset_stats,
            "config": get_config_snapshot("E20", n_folds=n_folds, n_repeats=n_repeats),
        },
        results_dir=run_dir,
    )
    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E20: Melodic + MERT + CLAP Fusion")
    parser.add_argument("--audio_dir",   default=AUDIO_DIR)
    parser.add_argument("--clap_model",  default=CLAP_PRIMARY)
    parser.add_argument("--mert_layer",  default=None)
    parser.add_argument("--svm_c",       type=float, default=SVM_C)
    add_cv_args(parser)
    args = parser.parse_args()
    run_e20(
        audio_dir=args.audio_dir,
        clap_model=args.clap_model,
        mert_layer=args.mert_layer,
        svm_c=args.svm_c,
        n_folds=args.n_folds,
        n_repeats=args.n_repeats,
)
