"""
E18: music2vec audio embeddings + ensemble with MERT & CLAP

Primary:  m-a-p/music2vec-v1 — HuBERT-based, music-specific, from the MERT team.
No fallback: if music2vec fails to load, the run stops. AST runs only when --beats_model is given explicitly.
  768-d mean-pooled embeddings of the last hidden state (16kHz input).

Models trained:
  SVM_BEATs  — 768-d music2vec/AST embeddings (frozen)
               ⚠️ The key name SVM_BEATs is only a label: BEATs is NOT used here, the model that
               actually runs is m-a-p/music2vec-v1 (reported as "music2vec-v1" in the paper).
  SVM_MERT   — 1024-d MERT-v1-330M embeddings (frozen)
  SVM_CLAP   — 512-d CLAP laion/larger_clap_general (frozen)

Ensemble (soft-vote, uniform weights):
  ENSEMBLE_BM    = avg(p_music2vec, p_MERT)
  ENSEMBLE_BC    = avg(p_music2vec, p_CLAP)
  ENSEMBLE_BMC   = avg(p_music2vec, p_MERT, p_CLAP)

Hypothesis: music2vec (music-specific HuBERT) adds a view different from MERT
and CLAP (text-audio); a diverse 3-way ensemble may improve on the two-encoder fusion.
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
from feature_extraction.beats_extractor import extract_beats_batch, release_beats, BEATS_PRIMARY
from feature_extraction.mert_extractor import extract_mert_batch, release_mert
from feature_extraction.clap_extractor import extract_clap_batch, release_clap, CLAP_PRIMARY
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from utils.cv_utils import make_cv, add_cv_args

logger = logging.getLogger(__name__)

CLAP_BATCH_SIZE  = 16
BEATS_BATCH_SIZE = 8
CLASS_NAMES = ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]

STREAM_NAMES = ["SVM_BEATs", "SVM_MERT", "SVM_CLAP"]
ENS_NAMES    = ["ENSEMBLE_BM", "ENSEMBLE_BC", "ENSEMBLE_BMC"]


def _fold_metrics(y_true, y_pred):
    fm = compute_all_metrics(y_true, y_pred)
    rd = classification_report(
        y_true, y_pred, output_dict=True,
        labels=[0, 1, 2, 3, 4], target_names=CLASS_NAMES, zero_division=0,
    )
    fm["f1_per_class"] = {c: rd[c]["f1-score"] for c in CLASS_NAMES}
    return fm


def run_e18(
    audio_dir=AUDIO_DIR,
    beats_model=BEATS_PRIMARY,
    clap_model=CLAP_PRIMARY,
    mert_layer=None,
    svm_c=5.0,
    n_folds=N_FOLDS,
    n_repeats=1,
):
    from sklearn.model_selection import StratifiedKFold

    effective_layer = MERT_LAYER if mert_layer is None else mert_layer

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"E18_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E18", run_dir)

    logger.info("=" * 60)
    logger.info("E18: Music2Vec/AST Embeddings + MERT + CLAP Ensemble")
    logger.info(f"Audio transformer: {beats_model}")
    logger.info(f"MERT layer: {effective_layer} | CLAP: {clap_model} | SVM C={svm_c}")
    logger.info("Streams: SVM_BEATs | SVM_MERT | SVM_CLAP")
    logger.info("Ensembles: BM | BC | BMC (soft-vote)")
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

    # ── 1. Music2Vec/AST embeddings (768-d, 16kHz) ────────────────
    logger.info("\nExtracting music2vec/AST embeddings (16kHz, mean-pool last hidden state)...")
    t0 = time.time()
    X_beats = extract_beats_batch(
        X_audio, sr=SAMPLE_RATE, batch_size=BEATS_BATCH_SIZE, model_name=beats_model
    )
    logger.info(f"Music2Vec/AST done: {X_beats.shape} in {(time.time()-t0)/60:.1f} min")
    release_beats()

    # ── 2. MERT embeddings (1024-d) ───────────────────────────────
    logger.info("\nExtracting MERT embeddings (frozen, mean-of-all-layers)...")
    t0 = time.time()
    X_mert = extract_mert_batch(
        X_audio, sr=SAMPLE_RATE, layer=effective_layer, batch_size=MERT_BATCH_SIZE
    )
    logger.info(f"MERT done: {X_mert.shape} in {(time.time()-t0)/60:.1f} min")
    release_mert()

    # ── 3. CLAP embeddings (512-d) ────────────────────────────────
    logger.info("\nExtracting CLAP embeddings (resample to 48kHz)...")
    t0 = time.time()
    X_clap = extract_clap_batch(
        X_audio, sr=SAMPLE_RATE, batch_size=CLAP_BATCH_SIZE, model_name=clap_model
    )
    logger.info(f"CLAP done: {X_clap.shape} in {(time.time()-t0)/60:.1f} min")
    release_clap()

    dataset_stats = {
        "total_samples": n_samples,
        "class_distribution": {str(k): v for k, v in dict(sorted(Counter(y_labels).items())).items()},
        "beats_dim": int(X_beats.shape[1]),
        "mert_dim": int(X_mert.shape[1]),
        "clap_dim": int(X_clap.shape[1]),
        "beats_model": beats_model,
        "clap_model": clap_model,
        "mert_layer": str(effective_layer),
        "svm_c": svm_c,
    }

    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    folds_list = list(skf.split(X_beats, y_labels))

    svm_proto = SVC(
        kernel="rbf", C=svm_c, gamma="scale",
        class_weight="balanced", probability=True, random_state=RANDOM_SEED,
    )

    stream_features = {"SVM_BEATs": X_beats, "SVM_MERT": X_mert, "SVM_CLAP": X_clap}

    stream_fold_results = {k: [] for k in STREAM_NAMES}
    stream_y_true      = {k: [] for k in STREAM_NAMES}
    stream_y_pred      = {k: [] for k in STREAM_NAMES}
    ens_fold_results   = {k: [] for k in ENS_NAMES}
    ens_y_true         = {k: [] for k in ENS_NAMES}
    ens_y_pred         = {k: [] for k in ENS_NAMES}

    t_total = time.time()
    for fold, (train_idx, val_idx) in enumerate(folds_list):
        logger.info(f"\n{'='*50}\nFOLD {fold+1}/{n_total_folds}\n{'='*50}")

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

        p_b = probas["SVM_BEATs"]
        p_m = probas["SVM_MERT"]
        p_c = probas["SVM_CLAP"]

        ens_preds = {
            "ENSEMBLE_BM":  (p_b + p_m) / 2.0,
            "ENSEMBLE_BC":  (p_b + p_c) / 2.0,
            "ENSEMBLE_BMC": (p_b + p_m + p_c) / 3.0,
        }
        for ename, p_ens in ens_preds.items():
            y_pred_e = p_ens.argmax(axis=1)
            ens_y_true[ename].extend(y_labels[val_idx].tolist())
            ens_y_pred[ename].extend(y_pred_e.tolist())
            fm = _fold_metrics(y_labels[val_idx], y_pred_e)
            ens_fold_results[ename].append(fm)
            logger.info(f"  {ename}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}")

    elapsed = time.time() - t_total
    all_results = {}

    logger.info("\n" + "=" * 60)
    logger.info("FINAL RESULTS")
    logger.info("=" * 60)

    for sname in STREAM_NAMES:
        mm = aggregate_fold_results(stream_fold_results[sname])
        all_results[sname] = build_result_entry(
            sname, "beats_stream", stream_fold_results[sname], mm,
            stream_y_true[sname], stream_y_pred[sname], [], elapsed,
        )
        save_partial_results(all_results, "E18", timestamp, results_dir=run_dir)
        logger.info(
            f"{sname}: Acc={mm['accuracy_mean']:.4f}+-{mm['accuracy_std']:.4f} "
            f"| F1w={mm['f1_weighted_mean']:.4f}"
        )
        visualize_after_training([], stream_y_true[sname], stream_y_pred[sname], sname)

    for ename in ENS_NAMES:
        mm = aggregate_fold_results(ens_fold_results[ename])
        all_results[ename] = build_result_entry(
            ename, "beats_ensemble", ens_fold_results[ename], mm,
            ens_y_true[ename], ens_y_pred[ename], [], elapsed,
        )
        save_partial_results(all_results, "E18", timestamp, results_dir=run_dir)
        logger.info(
            f"{ename}: Acc={mm['accuracy_mean']:.4f}+-{mm['accuracy_std']:.4f} "
            f"| F1w={mm['f1_weighted_mean']:.4f}"
        )
        visualize_after_training([], ens_y_true[ename], ens_y_pred[ename], ename)

    visualize_comparison(all_results, STREAM_NAMES + ENS_NAMES)

    serialize_and_save_results(
        all_results=all_results,
        approach_name="E18",
        timestamp=timestamp,
        extra_data={
            "dataset_stats": dataset_stats,
            "config": get_config_snapshot("E18", n_folds=n_folds, n_repeats=n_repeats),
        },
        results_dir=run_dir,
    )
    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E18: Music2Vec/AST + MERT + CLAP Ensemble",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python e18_three_encoders.py
  python e18_three_encoders.py --svm_c 10
        """,
    )
    parser.add_argument("--audio_dir",    default=AUDIO_DIR)
    parser.add_argument("--beats_model",  default=BEATS_PRIMARY)
    parser.add_argument("--clap_model",   default=CLAP_PRIMARY)
    parser.add_argument("--mert_layer",   default=None)
    parser.add_argument("--svm_c", type=float, default=5.0)
    add_cv_args(parser)
    args = parser.parse_args()
    run_e18(
        audio_dir=args.audio_dir,
        beats_model=args.beats_model,
        clap_model=args.clap_model,
        mert_layer=args.mert_layer,
        svm_c=args.svm_c,
        n_folds=args.n_folds,
        n_repeats=args.n_repeats,
)
