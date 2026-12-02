"""
E21: Multi-Modal Soft-Voting Ensemble

4 feature streams, each with its own SVM(probability=True):
  SVM_MERT   — 1024-d MERT-v1-330M mean-layer embeddings
  SVM_CLAP   — 512-d CLAP laion/larger_clap_general audio embeddings
  SVM_HC     — ~307-d handcrafted (MFCC+Mel+Chroma+Tonnetz+SpContrast+ZCR+RMS+Tempo)
  SVM_CONCAT — 1536-d [CLAP|MERT] feature concat

Ablation (soft-vote, uniform weights):
  ENSEMBLE_2WAY  = avg(p_mert, p_clap)                    -- mirrors E16 SVM_LATEFUSION
  ENSEMBLE_3WAY  = avg(p_mert, p_clap, p_hc)              -- adds handcrafted
  ENSEMBLE_4WAY  = avg(p_mert, p_clap, p_hc, p_concat)    -- full ensemble

Hypothesis: HC adds low-level acoustic cues (tempo, timbre, spectral shape)
that neural embeddings underweight; SVM_CONCAT adds cross-modal interaction
signal captured during joint scaling. 4-way ensemble maximises source diversity.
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
from feature_extraction.handcrafted_extended import extract_audio_features_mer
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from utils.cv_utils import make_cv, add_cv_args

logger = logging.getLogger(__name__)

CLAP_BATCH_SIZE = 16
CLASS_NAMES = ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]

STREAM_NAMES = ["SVM_MERT", "SVM_CLAP", "SVM_HC", "SVM_CONCAT"]
ENS_NAMES = ["ENSEMBLE_2WAY", "ENSEMBLE_3WAY", "ENSEMBLE_4WAY"]


def _fold_metrics(y_true, y_pred):
    fm = compute_all_metrics(y_true, y_pred)
    rd = classification_report(
        y_true, y_pred, output_dict=True,
        labels=[0, 1, 2, 3, 4], target_names=CLASS_NAMES, zero_division=0,
    )
    fm["f1_per_class"] = {c: rd[c]["f1-score"] for c in CLASS_NAMES}
    return fm


def run_e21(audio_dir=AUDIO_DIR, clap_model=CLAP_PRIMARY, mert_layer=None, svm_c=5.0, n_folds=N_FOLDS, n_repeats=1):
    from sklearn.model_selection import StratifiedKFold

    effective_layer = MERT_LAYER if mert_layer is None else mert_layer

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"E21_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E21", run_dir)

    logger.info("=" * 60)
    logger.info("E21: Multi-Modal Soft-Voting Ensemble")
    logger.info(f"CLAP: {clap_model} | MERT layer: {effective_layer} | SVM C={svm_c}")
    logger.info("Streams: SVM_MERT | SVM_CLAP | SVM_HC | SVM_CONCAT")
    logger.info("Ensembles: 2WAY(MERT+CLAP) | 3WAY(+HC) | 4WAY(+CONCAT)")
    logger.info("=" * 60)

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

    # ── 1. MERT embeddings (1024-d) ──────────────────────────────
    logger.info("\nExtracting MERT embeddings (frozen, mean-of-all-layers)...")
    t0 = time.time()
    X_mert = extract_mert_batch(
        X_audio, sr=SAMPLE_RATE, layer=effective_layer, batch_size=MERT_BATCH_SIZE
    )
    logger.info(f"MERT done: {X_mert.shape} in {(time.time()-t0)/60:.1f} min")
    release_mert()

    # ── 2. CLAP embeddings (512-d) ───────────────────────────────
    logger.info("\nExtracting CLAP embeddings (resample to 48kHz)...")
    t0 = time.time()
    X_clap = extract_clap_batch(
        X_audio, sr=SAMPLE_RATE, batch_size=CLAP_BATCH_SIZE, model_name=clap_model
    )
    logger.info(f"CLAP done: {X_clap.shape} in {(time.time()-t0)/60:.1f} min")
    release_clap()

    # ── 3. Handcrafted features ───────────────────────────────────
    logger.info("\nExtracting handcrafted features...")
    t0 = time.time()
    _sample_hc = extract_audio_features_mer(X_audio[0], sr=SAMPLE_RATE)
    hc_dim = len(_sample_hc)
    hc_list = [_sample_hc]
    for i, wav in enumerate(X_audio[1:], start=1):
        try:
            hc_list.append(extract_audio_features_mer(wav, sr=SAMPLE_RATE))
        except Exception as e:
            logger.warning(f"Sample {i}: HC failed ({e}), filling zeros")
            hc_list.append(np.zeros(hc_dim, dtype=np.float32))
        if (i + 1) % 100 == 0:
            logger.info(f"  HC {i+1}/{n_samples}")
    X_hc = np.array(hc_list, dtype=np.float32)
    logger.info(f"HC done: {X_hc.shape} ({hc_dim}-d) in {(time.time()-t0)/60:.1f} min")

    # ── 4. CONCAT [CLAP|MERT] (1536-d) ───────────────────────────
    X_concat = np.concatenate([X_clap, X_mert], axis=1)
    logger.info(
        f"Concat: {X_clap.shape[1]}d (CLAP) + {X_mert.shape[1]}d (MERT) = {X_concat.shape[1]}d"
    )

    dataset_stats = {
        "total_samples": n_samples,
        "class_distribution": {str(k): v for k, v in dict(sorted(Counter(y_labels).items())).items()},
        "mert_dim": int(X_mert.shape[1]),
        "clap_dim": int(X_clap.shape[1]),
        "hc_dim": hc_dim,
        "concat_dim": int(X_concat.shape[1]),
        "clap_model": clap_model,
        "mert_layer": str(effective_layer),
        "svm_c": svm_c,
    }

    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    folds_list = list(skf.split(X_mert, y_labels))

    svm_proto = SVC(
        kernel="rbf", C=svm_c, gamma="scale",
        class_weight="balanced", probability=True, random_state=RANDOM_SEED,
    )

    stream_features = {
        "SVM_MERT": X_mert,
        "SVM_CLAP": X_clap,
        "SVM_HC": X_hc,
        "SVM_CONCAT": X_concat,
    }
    stream_fold_results = {k: [] for k in STREAM_NAMES}
    stream_y_true = {k: [] for k in STREAM_NAMES}
    stream_y_pred = {k: [] for k in STREAM_NAMES}

    ens_fold_results = {k: [] for k in ENS_NAMES}
    ens_y_true = {k: [] for k in ENS_NAMES}
    ens_y_pred = {k: [] for k in ENS_NAMES}

    t_total = time.time()
    for fold, (train_idx, val_idx) in enumerate(folds_list):
        logger.info(f"\n{'='*50}")
        logger.info(f"FOLD {fold+1}/{n_total_folds}")
        logger.info(f"{'='*50}")

        probas = {}
        for sname in STREAM_NAMES:
            X_feat = stream_features[sname]
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_feat[train_idx])
            X_va = scaler.transform(X_feat[val_idx])
            clf = copy.deepcopy(svm_proto)
            clf.fit(X_tr, y_labels[train_idx])
            p = clf.predict_proba(X_va)
            probas[sname] = p
            y_pred_s = p.argmax(axis=1)
            stream_y_true[sname].extend(y_labels[val_idx].tolist())
            stream_y_pred[sname].extend(y_pred_s.tolist())
            fm = _fold_metrics(y_labels[val_idx], y_pred_s)
            stream_fold_results[sname].append(fm)
            logger.info(f"  {sname}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}")

        p2 = (probas["SVM_MERT"] + probas["SVM_CLAP"]) / 2.0
        p3 = (probas["SVM_MERT"] + probas["SVM_CLAP"] + probas["SVM_HC"]) / 3.0
        p4 = (probas["SVM_MERT"] + probas["SVM_CLAP"] + probas["SVM_HC"] + probas["SVM_CONCAT"]) / 4.0

        for ename, p_ens in zip(ENS_NAMES, [p2, p3, p4]):
            y_pred_e = p_ens.argmax(axis=1)
            ens_y_true[ename].extend(y_labels[val_idx].tolist())
            ens_y_pred[ename].extend(y_pred_e.tolist())
            fm = _fold_metrics(y_labels[val_idx], y_pred_e)
            ens_fold_results[ename].append(fm)
            logger.info(f"  {ename}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}")

    elapsed_total = time.time() - t_total
    all_results = {}

    logger.info("\n" + "=" * 60)
    logger.info("FINAL RESULTS")
    logger.info("=" * 60)

    for sname in STREAM_NAMES:
        mm = aggregate_fold_results(stream_fold_results[sname])
        all_results[sname] = build_result_entry(
            sname, "individual", stream_fold_results[sname], mm,
            stream_y_true[sname], stream_y_pred[sname], [], elapsed_total,
        )
        save_partial_results(all_results, "E21", timestamp, results_dir=run_dir)
        logger.info(
            f"{sname}: Acc={mm['accuracy_mean']:.4f}+-{mm['accuracy_std']:.4f} "
            f"| F1w={mm['f1_weighted_mean']:.4f}"
        )
        visualize_after_training([], stream_y_true[sname], stream_y_pred[sname], sname)

    for ename in ENS_NAMES:
        mm = aggregate_fold_results(ens_fold_results[ename])
        all_results[ename] = build_result_entry(
            ename, "ensemble", ens_fold_results[ename], mm,
            ens_y_true[ename], ens_y_pred[ename], [], elapsed_total,
        )
        save_partial_results(all_results, "E21", timestamp, results_dir=run_dir)
        logger.info(
            f"{ename}: Acc={mm['accuracy_mean']:.4f}+-{mm['accuracy_std']:.4f} "
            f"| F1w={mm['f1_weighted_mean']:.4f}"
        )
        visualize_after_training([], ens_y_true[ename], ens_y_pred[ename], ename)

    visualize_comparison(all_results, STREAM_NAMES + ENS_NAMES)

    serialize_and_save_results(
        all_results=all_results,
        approach_name="E21",
        timestamp=timestamp,
        extra_data={
            "dataset_stats": dataset_stats,
            "config": get_config_snapshot("E21", n_folds=n_folds, n_repeats=n_repeats),
        },
        results_dir=run_dir,
    )
    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E21: Multi-Modal Soft-Voting Ensemble",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python e21_audio_streams.py
  python e21_audio_streams.py --svm_c 10
        """,
    )
    parser.add_argument("--audio_dir", default=AUDIO_DIR)
    parser.add_argument("--clap_model", default=CLAP_PRIMARY)
    parser.add_argument("--mert_layer", default=None)
    parser.add_argument("--svm_c", type=float, default=5.0, help="SVM RBF C (default=5.0)")
    add_cv_args(parser)
    args = parser.parse_args()
    run_e21(
        audio_dir=args.audio_dir,
        clap_model=args.clap_model,
        mert_layer=args.mert_layer,
        svm_c=args.svm_c,
        n_folds=args.n_folds,
        n_repeats=args.n_repeats,
)
