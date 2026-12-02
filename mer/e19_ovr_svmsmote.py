"""
E19: OVR Binary Decomposition + SVMSMOTE + ExtraTrees (NDF proxy)

Inspired by COVID-19 cough detection pipeline
(COVID-19-Detection-from-Cough-Sound/Codes/Proposed_COVID_19_Detection...ipynb):
  - OVR decompose 5-class → 5 binary problems
  - ExtraTrees feature selection per binary (fast alternative to COVID's RFECV)
  - SVMSMOTE: oversample minority near SVM decision boundary
  - ExtraTreesClassifier as NDF proxy + SVM (same spirit as COVID forest model)
  - argmax of binary probabilities → final multi-class prediction

Binary imbalance in MIREX 857 clips (OVR):
  Dynamic vs Rest:  166/857 = 19.4% positive
  Happy vs Rest:    158/857 = 18.4%  ← weakest class
  Sad vs Rest:      197/857 = 23.0%
  Relaxing vs Rest: 181/857 = 21.1%
  Anxious vs Rest:  155/857 = 18.1%

Models:
  BASELINE_CONCAT — standard multi-class SVM on 1536-d (reference ≈ E16 SVM_CONCAT)
  OVR_SVM         — OVR + SVMSMOTE + feature select + SVM per binary
  OVR_ET          — OVR + SVMSMOTE + feature select + ExtraTrees (NDF proxy)
  OVR_ENSEMBLE    — avg(p_OVR_SVM, p_OVR_ET)
  OVR_*_SMOTE     — the same three models with plain SMOTE oversampling:
                    compares SVMSMOTE and SMOTE on the same folds and the same selected features


Requires: pip install imbalanced-learn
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
from feature_extraction.mert_extractor import extract_mert_batch, release_mert
from feature_extraction.clap_extractor import extract_clap_batch, release_clap, CLAP_PRIMARY
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import StratifiedKFold
from utils.cv_utils import make_cv, add_cv_args

logger = logging.getLogger(__name__)

CLASS_NAMES = ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]
CLAP_BATCH_SIZE = 16
# The two oversamplers run in the SAME run, on the same folds and the same selected features.
# Keys without suffix = SVMSMOTE (as described in the paper); suffix _SMOTE = plain SMOTE.
# No fallback: if an oversampler fails, the run stops.
OVERSAMPLERS = {"svmsmote": "", "smote": "_SMOTE"}
OVR_BASE = ["OVR_SVM", "OVR_ET", "OVR_ENSEMBLE"]
MODEL_NAMES = ["BASELINE_CONCAT"] + [b + suf for suf in OVERSAMPLERS.values() for b in OVR_BASE]


def _fold_metrics(y_true, y_pred):
    fm = compute_all_metrics(np.array(y_true), np.array(y_pred))
    rd = classification_report(
        y_true, y_pred, output_dict=True,
        labels=[0, 1, 2, 3, 4], target_names=CLASS_NAMES, zero_division=0,
    )
    fm["f1_per_class"] = {c: rd[c]["f1-score"] for c in CLASS_NAMES}
    return fm


def _select_features(X_tr, y_tr_bin, X_va, n_estimators=50):
    """
    ExtraTrees feature importance → SelectFromModel(threshold='mean').
    Returns (X_tr_sel, X_va_sel, n_selected).
    """
    et = ExtraTreesClassifier(
        n_estimators=n_estimators, random_state=RANDOM_SEED,
        class_weight="balanced", n_jobs=-1,
    )
    et.fit(X_tr, y_tr_bin)
    selector = SelectFromModel(et, threshold="mean", prefit=True)
    return selector.transform(X_tr), selector.transform(X_va), int(selector.transform(X_tr).shape[1])


def _smote_balance(X_tr, y_tr_bin, random_state, method):
    """method = 'svmsmote' | 'smote'. No fallback: stops on error."""
    from imblearn.over_sampling import SMOTE, SVMSMOTE
    sampler = {"svmsmote": SVMSMOTE, "smote": SMOTE}[method](random_state=random_state)
    return sampler.fit_resample(X_tr, y_tr_bin)


def _ovr_train_predict(X_tr, y_tr, X_va, svm_c):
    """
    One-vs-Rest binary decomposition. For each class c:
      1. ExtraTrees feature selection on (X_tr, y_tr_bin)
      2. SVMSMOTE balancing on selected features
      3. SVM + ExtraTrees trained on balanced data
      4. Predict P(c | X_va)

    Returns:
      {method: (proba_svm, proba_et)} for every oversampler in OVERSAMPLERS;
      proba_*: (n_val, NUM_CLASSES) — P(class_c | x) for every c.
      Step 1 (feature selection) is done once and shared by every oversampler.
    """
    n_val = len(X_va)
    out = {m: (np.zeros((n_val, NUM_CLASSES), dtype=np.float32),
               np.zeros((n_val, NUM_CLASSES), dtype=np.float32)) for m in OVERSAMPLERS}

    for c in range(NUM_CLASSES):
        y_tr_bin = (y_tr == c).astype(int)
        n_pos = int(y_tr_bin.sum())
        n_neg = int((1 - y_tr_bin).sum())

        # Step 1: feature selection on original imbalanced data
        X_tr_sel, X_va_sel, n_sel = _select_features(X_tr, y_tr_bin, X_va)

        for method, (proba_svm, proba_et) in out.items():
            # Step 2: oversampling on selected features
            X_tr_bal, y_tr_bal = _smote_balance(X_tr_sel, y_tr_bin, RANDOM_SEED, method)
            cnt = dict(Counter(y_tr_bal.tolist()))
            logger.info(
                f"  [{CLASS_NAMES[c]:9s}] {method:8s} features={n_sel:4d} | "
                f"before: {n_pos}:{n_neg} | after: {cnt}"
            )

            # Step 3a: SVM binary
            svm = SVC(
                kernel="rbf", C=svm_c, gamma="scale",
                probability=True, class_weight="balanced", random_state=RANDOM_SEED,
            )
            svm.fit(X_tr_bal, y_tr_bal)
            proba_svm[:, c] = svm.predict_proba(X_va_sel)[:, 1]

            # Step 3b: ExtraTrees binary (NDF proxy)
            et = ExtraTreesClassifier(
                n_estimators=200, class_weight="balanced",
                random_state=RANDOM_SEED, n_jobs=-1,
            )
            et.fit(X_tr_bal, y_tr_bal)
            proba_et[:, c] = et.predict_proba(X_va_sel)[:, 1]

    return out


def run_e19(
    audio_dir=AUDIO_DIR,
    clap_model=CLAP_PRIMARY,
    mert_layer=None,
    svm_c=5.0,
    n_folds=N_FOLDS,
    n_repeats=1,
):
    effective_layer = MERT_LAYER if mert_layer is None else mert_layer

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"E19_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E19", run_dir)

    logger.info("=" * 65)
    logger.info("E19: OVR + SVMSMOTE + ExtraTrees (NDF proxy)")
    logger.info(f"MERT layer: {effective_layer} | CLAP: {clap_model} | SVM C={svm_c}")
    logger.info("Inspired by COVID-19 cough detection pipeline")
    logger.info(f"Models: {' | '.join(MODEL_NAMES)}")
    logger.info("=" * 65)

    # ── 0. Load & preprocess audio ────────────────────────────────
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
    dist = dict(sorted(Counter(y_labels.tolist()).items()))
    logger.info(f"Dataset: {n_samples} samples | dist={dist}")

    # ── 1. MERT embeddings (1024-d) ───────────────────────────────
    logger.info("\nExtracting MERT embeddings...")
    t0 = time.time()
    X_mert = extract_mert_batch(
        X_audio, sr=SAMPLE_RATE, layer=effective_layer,
        batch_size=MERT_BATCH_SIZE,
    )
    logger.info(f"MERT done: {X_mert.shape} in {(time.time()-t0)/60:.1f} min")
    release_mert()

    # ── 2. CLAP embeddings (512-d) ────────────────────────────────
    logger.info("\nExtracting CLAP embeddings...")
    t0 = time.time()
    X_clap = extract_clap_batch(
        X_audio, sr=SAMPLE_RATE, batch_size=CLAP_BATCH_SIZE, model_name=clap_model,
    )
    logger.info(f"CLAP done: {X_clap.shape} in {(time.time()-t0)/60:.1f} min")
    release_clap()

    # ── 3. Concatenate → 1536-d ───────────────────────────────────
    X_concat = np.concatenate([X_mert, X_clap], axis=1)
    logger.info(f"Concat: {X_concat.shape}")

    dataset_stats = {
        "total_samples": n_samples,
        "class_distribution": {str(k): v for k, v in dist.items()},
        "mert_dim": int(X_mert.shape[1]),
        "clap_dim": int(X_clap.shape[1]),
        "concat_dim": int(X_concat.shape[1]),
        "clap_model": clap_model,
        "mert_layer": str(effective_layer),
        "svm_c": svm_c,
        "oversamplers": {m: (suf or "(no suffix)") for m, suf in OVERSAMPLERS.items()},
    }

    # ── 4. 5-fold CV ─────────────────────────────────────────────
    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    folds_list = list(skf.split(X_concat, y_labels))

    # Accumulators
    fold_results = {m: [] for m in MODEL_NAMES}
    y_true_all  = {m: [] for m in MODEL_NAMES}
    y_pred_all  = {m: [] for m in MODEL_NAMES}

    t_total = time.time()
    for fold, (train_idx, val_idx) in enumerate(folds_list):
        logger.info(f"\n{'='*55}\nFOLD {fold+1}/{n_total_folds}\n{'='*55}")

        X_tr_raw = X_concat[train_idx]
        X_va_raw = X_concat[val_idx]
        y_tr     = y_labels[train_idx]
        y_va     = y_labels[val_idx]

        # StandardScaler on CONCAT
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr_raw)
        X_va = scaler.transform(X_va_raw)

        # ── 4a. BASELINE: standard multi-class SVM ───────────────
        logger.info("  [BASELINE_CONCAT] standard SVM multi-class...")
        svm_base = SVC(
            kernel="rbf", C=svm_c, gamma="scale",
            probability=True, class_weight="balanced", random_state=RANDOM_SEED,
        )
        svm_base.fit(X_tr, y_tr)
        y_pred_base = svm_base.predict(X_va)
        fm = _fold_metrics(y_va, y_pred_base)
        fold_results["BASELINE_CONCAT"].append(fm)
        y_true_all["BASELINE_CONCAT"].extend(y_va.tolist())
        y_pred_all["BASELINE_CONCAT"].extend(y_pred_base.tolist())
        logger.info(
            f"  BASELINE_CONCAT: Acc={fm['accuracy']:.4f} | F1w={fm['f1_weighted']:.4f}"
        )

        # ── 4b. OVR: binary decomposition ────────────────────────
        logger.info("  [OVR] binary decomposition (5 classes)...")
        t_ovr = time.time()
        ovr_out = _ovr_train_predict(X_tr, y_tr, X_va, svm_c)
        logger.info(f"  OVR done in {(time.time()-t_ovr)/60:.1f} min")

        for method, suf in OVERSAMPLERS.items():
            proba_svm, proba_et = ovr_out[method]
            preds = {
                "OVR_SVM": proba_svm.argmax(axis=1),
                "OVR_ET": proba_et.argmax(axis=1),
                "OVR_ENSEMBLE": ((proba_svm + proba_et) / 2.0).argmax(axis=1),
            }
            for base, y_pred in preds.items():
                key = base + suf
                fm = _fold_metrics(y_va, y_pred)
                fold_results[key].append(fm)
                y_true_all[key].extend(y_va.tolist())
                y_pred_all[key].extend(y_pred.tolist())
                logger.info(
                    f"  {key:<19s} Acc={fm['accuracy']:.4f} | F1w={fm['f1_weighted']:.4f}"
                )

    elapsed = time.time() - t_total

    # ── 5. Aggregate & report ─────────────────────────────────────
    all_results = {}
    logger.info("\n" + "=" * 65)
    logger.info("FINAL RESULTS")
    logger.info("=" * 65)

    conditions = {"BASELINE_CONCAT": "baseline"}
    for method, suf in OVERSAMPLERS.items():
        for base in OVR_BASE:
            conditions[base + suf] = f"{base.lower()}_{method}"
    for m in MODEL_NAMES:
        mm = aggregate_fold_results(fold_results[m])
        all_results[m] = build_result_entry(
            m, conditions[m], fold_results[m], mm,
            y_true_all[m], y_pred_all[m], [], elapsed,
        )
        save_partial_results(all_results, "E19", timestamp, results_dir=run_dir)
        logger.info(
            f"{m:<20} Acc={mm['accuracy_mean']:.4f}±{mm['accuracy_std']:.4f} "
            f"| F1w={mm['f1_weighted_mean']:.4f}"
        )
        visualize_after_training([], y_true_all[m], y_pred_all[m], m)

    visualize_comparison(all_results, MODEL_NAMES)

    serialize_and_save_results(
        all_results=all_results,
        approach_name="E19",
        timestamp=timestamp,
        extra_data={"dataset_stats": dataset_stats, "config": get_config_snapshot("E19", n_folds=n_folds, n_repeats=n_repeats)},
        results_dir=run_dir,
    )
    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E19: OVR+SVMSMOTE+ExtraTrees (NDF proxy)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python e19_ovr_svmsmote.py
  python e19_ovr_svmsmote.py --svm_c 10
        """,
    )
    parser.add_argument("--audio_dir",   default=AUDIO_DIR)
    parser.add_argument("--clap_model",  default=CLAP_PRIMARY)
    parser.add_argument("--mert_layer",  default=None)
    parser.add_argument("--svm_c", type=float, default=5.0)
    add_cv_args(parser)
    args = parser.parse_args()
    run_e19(
        audio_dir=args.audio_dir,
        clap_model=args.clap_model,
        mert_layer=args.mert_layer,
        svm_c=args.svm_c,
        n_folds=args.n_folds,
        n_repeats=args.n_repeats,
)
