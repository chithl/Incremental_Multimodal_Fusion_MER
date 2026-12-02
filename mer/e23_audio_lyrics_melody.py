"""
E23: MERT + CLAP + Melodic (HPSS+yin) + Sentence-BERT Lyrics (4-way Fusion)

Motivation:
  Panda et al. (CMMR'2013) achieved 64% F-measure on the same MIREX-like dataset
  using SA+MA (standard audio + melodic) features. Their key insight: melodic features
  (pitch contour, vibrato, pitch range via the Melodia algorithm) are highly
  complementary to standard audio features.

  E22 replaces handcrafted audio with MERT+CLAP and BOW lyrics with Sentence-BERT,
  but has no melodic features.

  E23 adds 58-d melodic features extracted by HPSS + yin (harmonic-percussive separation,
  then yin pitch tracking; feature_extraction/basicpitch_features.py, MER_FORCE_HPSS_YIN=1
  by default) and combines them with MERT + CLAP + Sentence-BERT in early and weighted fusion.
  The result key SVM_MELODIC_BP keeps its historical name ("BP" = basic-pitch, an optional
  extractor that the paper does not use); its features are HPSS + yin.

Models evaluated on the 732-clip lyrics subset (repeated stratified CV, 5 folds x 5 repetitions):
  SVM_MELODIC_BP   — 58-d HPSS + yin melodic features only
  SVM_MERT         — MERT-v1-330M 1024-d frozen (ref)
  SVM_CLAP         — CLAP 512-d frozen (ref)
  SVM_AUDIO        — MERT+CLAP 1536-d (ref ≈ E22 SVM_AUDIO)
  SVM_LYRICS       — Sentence-BERT 768-d (ref ≈ E22 SVM_LYRICS)
  SVM_AUDIO_MEL    — MERT+CLAP+Melodic 1594-d (audio + new melodic)
  EARLY_FUSION     — MERT+CLAP+BERT 2304-d ← main configuration (RQ2: EARLY_FUSION vs SVM_AUDIO)
  FULL_FUSION      — MERT+CLAP+BERT+Melodic 2362-d (RQ3: FULL_FUSION vs EARLY_FUSION)
  WEIGHTED_FUSION  — α*p_audio_mel + (1-α)*p_lyrics, α grid-searched on val
                     (α chosen on the inner validation split)

Dataset: 732 clips with lyrics (same subset as E22).
  903 → quality filter → 857 → intersect with lyrics → 732.
  (764 is the pre-quality-filter count; do not quote it as this run's population.)
Runtime: ~70-85 min on Kaggle T4
  melody ~20 min | MERT ~20 min | CLAP ~20 min | BERT ~5 min | CV ~5 min

Reference:
  Panda et al. CMMR'2013 — SA+MA+MIDI: 64% F-measure on 903 MIREX-like clips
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
    get_config_snapshot, AUDIO_DIR, LYRICS_DIR, SAMPLE_RATE,
    NUM_CLASSES, N_FOLDS, RANDOM_SEED, RESULTS_DIR, CHECKPOINT_DIR,
    MERT_LAYER, MERT_BATCH_SIZE,
)
from utils.data_loader import load_audio_dataset, setup_approach_logging, teardown_approach_logging
from utils.result_utils import (
    aggregate_fold_results, build_result_entry,
    serialize_and_save_results, save_partial_results, visualize_after_training, visualize_comparison,
)
from preprocessing.audio_preprocessing import filter_dataset_by_quality
from feature_extraction.mert_extractor import extract_mert_batch, release_mert
from feature_extraction.clap_extractor import extract_clap_batch, release_clap, CLAP_PRIMARY
from feature_extraction.basicpitch_features import (
    extract_basicpitch_batch, N_BASICPITCH_FEATURES, _BASICPITCH_AVAILABLE,
)
from e22_audio_lyrics import (
    _build_lyrics_map, _clean_lyrics, _match_lyrics,
    extract_bert_embeddings,
    BERT_PRIMARY, BERT_BATCH,
)
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, select_alpha_inner

logger = logging.getLogger(__name__)

CLASS_NAMES = ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]
CLAP_BATCH  = 16
SVM_C       = 5.0

MODEL_NAMES = [
    "SVM_MELODIC_BP",
    "SVM_MERT",
    "SVM_CLAP",
    "SVM_AUDIO",
    "SVM_LYRICS",
    "SVM_AUDIO_MEL",
    "EARLY_FUSION",
    "FULL_FUSION",
    "WEIGHTED_FUSION",
]


def _fold_metrics(y_true, y_pred):
    fm = compute_all_metrics(np.array(y_true), np.array(y_pred))
    rd = classification_report(
        y_true, y_pred, output_dict=True,
        labels=[0, 1, 2, 3, 4], target_names=CLASS_NAMES, zero_division=0,
    )
    fm["f1_per_class"] = {c: rd[c]["f1-score"] for c in CLASS_NAMES}
    return fm


def _svm(C=SVM_C, proba=False):
    return SVC(
        kernel="rbf", C=C, gamma="scale",
        class_weight="balanced", probability=proba, random_state=RANDOM_SEED,
    )


def _ckpt_save(arr, name, ckpt_dir):
    path = os.path.join(ckpt_dir, f"{name}.npy")
    np.save(path, arr)
    logger.info(f"  checkpoint saved  : {name}.npy  {arr.shape}")


def _ckpt_load(name, ckpt_dir):
    path = os.path.join(ckpt_dir, f"{name}.npy")
    if os.path.isfile(path):
        arr = np.load(path)
        logger.info(f"  checkpoint loaded : {name}.npy  {arr.shape}")
        return arr
    return None


# α of weighted fusion is selected on the inner validation split: utils/repro.select_alpha_inner

def run_e23(
    audio_dir=AUDIO_DIR,
    lyrics_dir=LYRICS_DIR,
    bert_model=BERT_PRIMARY,
    clap_model=CLAP_PRIMARY,
    mert_layer=None,
    svm_c=SVM_C,
    n_folds=N_FOLDS,
    n_repeats=1,
):
    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    effective_layer = MERT_LAYER if mert_layer is None else mert_layer

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir    = os.path.join(RESULTS_DIR, f"E23_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E23", run_dir)

    ckpt_dir = os.path.join(CHECKPOINT_DIR, "E23")
    os.makedirs(ckpt_dir, exist_ok=True)

    logger.info("=" * 70)
    logger.info("E23: MERT + CLAP + HPSS+yin melodic features + Sentence-BERT (4-way)")
    logger.info(f"Checkpoint dir: {ckpt_dir}")
    logger.info(f"BERT: {bert_model} | MERT layer: {effective_layer} | CLAP: {clap_model}")
    logger.info(f"SVM C={svm_c} | CV: {cv_desc}")
    logger.info("Ref: Panda'2013 SA+MA = 64% F-measure")
    logger.info("=" * 70)

    # ── 0. Load & preprocess audio ─────────────────────────────
    all_paths, all_labels = load_audio_dataset(audio_dir)
    # Single-pass quality filter — loads each file once and caches the audio
    all_paths, all_labels, _, raw_audio = filter_dataset_by_quality(
        all_paths, all_labels, return_audio=True
    )
    raw_paths = all_paths
    raw_labels = all_labels
    logger.info(f"Preprocessed {len(raw_audio)} clips total")

    # ── 1. Match with lyrics (same logic as E22) ───────────────
    lyrics_map = _build_lyrics_map(lyrics_dir)
    logger.info(f"Lyrics map: {len(lyrics_map)} files in {lyrics_dir}")

    matched_idx, lyrics_texts = _match_lyrics(raw_paths, lyrics_map)
    logger.info(
        f"Matched {len(matched_idx)}/{len(raw_paths)} clips with lyrics "
        f"({len(raw_paths) - len(matched_idx)} excluded)"
    )

    X_audio = raw_audio[np.array(matched_idx)]
    y_labels = np.array([raw_labels[i] for i in matched_idx])
    if y_labels.min() == 1:
        y_labels -= 1

    n = len(y_labels)
    dist = dict(sorted(Counter(y_labels.tolist()).items()))
    logger.info(f"Dataset: {n} clips | dist={dist}")

    # ── 2. melodic features (58-d) — checkpoint ────────────────
    _extractor_name = "basic-pitch" if _BASICPITCH_AVAILABLE else "HPSS+yin"
    logger.info(f"\n--- Extracting melodic features ({N_BASICPITCH_FEATURES}-d) via {_extractor_name} ---")
    X_melodic = _ckpt_load("X_melodic", ckpt_dir)
    if X_melodic is None or X_melodic.shape[0] != n:
        t0 = time.time()
        X_melodic = extract_basicpitch_batch(X_audio, sr=SAMPLE_RATE)
        _ckpt_save(X_melodic, "X_melodic", ckpt_dir)
        logger.info(f"Melodic done: {X_melodic.shape} in {(time.time()-t0)/60:.1f} min")
    logger.info(f"  non-zero: {(X_melodic.sum(axis=1) != 0).sum()}/{n}")

    # ── 3. MERT embeddings (1024-d) — checkpoint ───────────────
    logger.info("\n--- Extracting MERT embeddings (1024-d) ---")
    X_mert = _ckpt_load("X_mert", ckpt_dir)
    if X_mert is None or X_mert.shape[0] != n:
        t0 = time.time()
        X_mert = extract_mert_batch(
            X_audio, sr=SAMPLE_RATE, layer=effective_layer,
            batch_size=MERT_BATCH_SIZE,
        )
        _ckpt_save(X_mert, "X_mert", ckpt_dir)
        logger.info(f"MERT done: {X_mert.shape} in {(time.time()-t0)/60:.1f} min")
    release_mert()

    # ── 4. CLAP embeddings (512-d) — checkpoint ────────────────
    logger.info(f"\n--- Extracting CLAP embeddings (512-d) [{clap_model}] ---")
    X_clap = _ckpt_load("X_clap", ckpt_dir)
    if X_clap is None or X_clap.shape[0] != n:
        t0 = time.time()
        X_clap = extract_clap_batch(
            X_audio, sr=SAMPLE_RATE, batch_size=CLAP_BATCH, model_name=clap_model,
        )
        _ckpt_save(X_clap, "X_clap", ckpt_dir)
        logger.info(f"CLAP done: {X_clap.shape} in {(time.time()-t0)/60:.1f} min")
    release_clap()

    # ── 5. Sentence-BERT lyrics (768-d) — checkpoint ───────────
    logger.info("\n--- Encoding lyrics with Sentence-BERT ---")
    X_bert_cached = _ckpt_load("X_bert", ckpt_dir)
    if X_bert_cached is not None and X_bert_cached.shape[0] == len(lyrics_texts):
        X_bert      = X_bert_cached
        loaded_bert = bert_model + " (from checkpoint)"
        bert_dim    = X_bert.shape[1]
    else:
        t0 = time.time()
        X_bert, loaded_bert = extract_bert_embeddings(lyrics_texts, bert_model, BERT_BATCH)
        bert_dim = X_bert.shape[1]
        _ckpt_save(X_bert, "X_bert", ckpt_dir)
        logger.info(f"BERT done: {X_bert.shape} in {(time.time()-t0)/60:.1f} min")
    logger.info(f"BERT model: {loaded_bert} | bert_dim={bert_dim}")

    # ── 6. Build feature matrices ──────────────────────────────
    X_audio_concat = np.concatenate([X_mert, X_clap], axis=1)              # 1536-d
    X_audio_mel    = np.concatenate([X_mert, X_clap, X_melodic], axis=1)   # 1594-d
    X_early        = np.concatenate([X_mert, X_clap, X_bert], axis=1)      # 2304-d
    X_full         = np.concatenate([X_mert, X_clap, X_bert, X_melodic], axis=1)  # 2362-d

    logger.info(
        f"\nFeature dimensions:\n"
        f"  MERT:        {X_mert.shape[1]}-d\n"
        f"  CLAP:        {X_clap.shape[1]}-d\n"
        f"  BERT:        {bert_dim}-d\n"
        f"  Melodic(BP): {X_melodic.shape[1]}-d\n"
        f"  SVM_AUDIO:   {X_audio_concat.shape[1]}-d\n"
        f"  SVM_AUDIO_MEL: {X_audio_mel.shape[1]}-d\n"
        f"  EARLY_FUSION:  {X_early.shape[1]}-d\n"
        f"  FULL_FUSION:   {X_full.shape[1]}-d"
    )

    dataset_stats = {
        "total_clips":      len(raw_paths),
        "lyrics_matched":   n,
        "lyrics_excluded":  len(raw_paths) - n,
        "class_distribution": {str(k): int(v) for k, v in dist.items()},
        "bert_model":       loaded_bert,
        "bert_dim":         int(bert_dim),
        "mert_dim":         int(X_mert.shape[1]),
        "clap_dim":         int(X_clap.shape[1]),
        "melodic_dim":      int(X_melodic.shape[1]),
        "melodic_extractor": "basic-pitch" if _BASICPITCH_AVAILABLE else "HPSS+yin",
        "clap_model":       clap_model,
        "mert_layer":       str(effective_layer),
        "svm_c":            svm_c,
        "n_basicpitch_feat": N_BASICPITCH_FEATURES,
        "n_folds":          n_folds,
        "n_repeats":        n_repeats,
        "n_total_folds":    n_total_folds,
    }

    # ── 7. CV ──────────────────────────────────────────────────
    fold_results = {m: [] for m in MODEL_NAMES}
    y_true_all   = {m: [] for m in MODEL_NAMES}
    y_pred_all   = {m: [] for m in MODEL_NAMES}
    alpha_log    = []
    alpha_iv_acc, alpha_iv_n = [], []  # accuracy and size of the inner validation split during the α search

    t_total = time.time()
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_full, y_labels)):
        logger.info(f"\n{'='*60}\nFOLD {fold+1}/{n_total_folds}\n{'='*60}")
        y_tr, y_va = y_labels[tr_idx], y_labels[va_idx]

        def _scale(X):
            sc = StandardScaler()
            return sc.fit_transform(X[tr_idx]), sc.transform(X[va_idx])

        Xtr_mel,   Xva_mel   = _scale(X_melodic)
        Xtr_mert,  Xva_mert  = _scale(X_mert)
        Xtr_clap,  Xva_clap  = _scale(X_clap)
        Xtr_aud,   Xva_aud   = _scale(X_audio_concat)
        Xtr_bert,  Xva_bert  = _scale(X_bert)
        Xtr_audm,  Xva_audm  = _scale(X_audio_mel)
        Xtr_early, Xva_early = _scale(X_early)
        Xtr_full,  Xva_full  = _scale(X_full)

        preds = {}

        # SVMs use predict() — no Platt calibration needed ───
        for svm_name, Xtr, Xva in [
            ("SVM_MELODIC_BP", Xtr_mel,   Xva_mel),
            ("SVM_MERT",       Xtr_mert,  Xva_mert),
            ("SVM_CLAP",       Xtr_clap,  Xva_clap),
            ("SVM_AUDIO",      Xtr_aud,   Xva_aud),
            ("EARLY_FUSION",   Xtr_early, Xva_early),
            ("FULL_FUSION",    Xtr_full,  Xva_full),
        ]:
            clf = _svm(svm_c, proba=False)
            clf.fit(Xtr, y_tr)
            preds[svm_name] = clf.predict(Xva)  # 1-D

        # SVMs need predict_proba() for WEIGHTED_FUSION ─────────
        # SVM_LYRICS
        clf = _svm(svm_c, proba=True)
        clf.fit(Xtr_bert, y_tr)
        preds["SVM_LYRICS"] = clf.predict_proba(Xva_bert)      # 2-D

        # SVM_AUDIO_MEL
        clf = _svm(svm_c, proba=True)
        clf.fit(Xtr_audm, y_tr)
        preds["SVM_AUDIO_MEL"] = clf.predict_proba(Xva_audm)   # 2-D

        # WEIGHTED_FUSION: α*p_audio_mel + (1-α)*p_lyrics ─────
        # α searched on the inner validation split of the training portion, not on the test fold
        set_global_seed(RANDOM_SEED + fold)
        best_a, best_acc, _n_iv = select_alpha_inner(
            [X_audio_mel], [X_bert], y_labels, tr_idx, fold,
            lambda: _svm(svm_c, proba=True))
        alpha_log.append(best_a)
        alpha_iv_acc.append(best_acc)
        alpha_iv_n.append(_n_iv)
        preds["WEIGHTED_FUSION"] = (
            best_a * preds["SVM_AUDIO_MEL"]
            + (1.0 - best_a) * preds["SVM_LYRICS"]
        )                                                       # 2-D
        logger.info(
            f"  WEIGHTED_FUSION best α={best_a:.2f} (val_acc={best_acc:.4f})"
        )

        # ── Accumulate ────────────────────────────────────────
        # preds[mname] is 1-D (predict) or 2-D (predict_proba / blend)
        for mname in MODEL_NAMES:
            p = preds[mname]
            y_pred = p.argmax(axis=1) if p.ndim == 2 else p
            fm = _fold_metrics(y_va, y_pred)
            fold_results[mname].append(fm)
            y_true_all[mname].extend(y_va.tolist())
            y_pred_all[mname].extend(y_pred.tolist())
            logger.info(
                f"  {mname:<18}: Acc={fm['accuracy']:.4f} | F1w={fm['f1_weighted']:.4f}"
            )

    elapsed = time.time() - t_total
    logger.info(f"\nTotal CV time: {elapsed/60:.1f} min")
    logger.info(f"WEIGHTED_FUSION α per fold: {[f'{a:.2f}' for a in alpha_log]}")
    logger.info(f"Mean α: {np.mean(alpha_log):.2f}")

    # ── 8. Aggregate, visualize, save ─────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("FINAL RESULTS")
    logger.info("=" * 70)

    all_results = {}
    for m in MODEL_NAMES:
        mm = aggregate_fold_results(fold_results[m])
        all_results[m] = build_result_entry(
            m, "multimodal_fusion", fold_results[m], mm,
            y_true_all[m], y_pred_all[m], [], elapsed,
        )
        save_partial_results(all_results, "E23", timestamp, results_dir=run_dir)
        logger.info(
            f"  {m:<20}: Acc={mm['accuracy_mean']:.4f}±{mm['accuracy_std']:.4f} "
            f"| F1w={mm['f1_weighted_mean']:.4f}"
        )
        visualize_after_training([], y_true_all[m], y_pred_all[m], m)

    visualize_comparison(all_results, MODEL_NAMES)

    dataset_stats["alpha_per_fold"] = alpha_log
    dataset_stats["alpha_inner_val_acc_per_fold"] = alpha_iv_acc
    dataset_stats["alpha_inner_val_n_per_fold"] = alpha_iv_n
    dataset_stats["mean_alpha"]     = float(np.mean(alpha_log))

    serialize_and_save_results(
        all_results=all_results,
        approach_name="E23",
        timestamp=timestamp,
        extra_data={
            "dataset_stats": dataset_stats,
            "config": get_config_snapshot("E23", n_folds=n_folds, n_repeats=n_repeats),
        },
        results_dir=run_dir,
    )
    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E23: MERT+CLAP+HPSS+yin melody+Sentence-BERT 4-way Fusion"
    )
    parser.add_argument("--audio_dir",  default=AUDIO_DIR)
    parser.add_argument("--lyrics_dir", default=LYRICS_DIR)
    parser.add_argument("--bert_model", default=BERT_PRIMARY)
    parser.add_argument("--clap_model", default=CLAP_PRIMARY)
    parser.add_argument("--mert_layer", default=None)
    parser.add_argument("--svm_c", type=float, default=SVM_C)
    add_cv_args(parser)
    args = parser.parse_args()
    run_e23(
        audio_dir=args.audio_dir,
        lyrics_dir=args.lyrics_dir,
        bert_model=args.bert_model,
        clap_model=args.clap_model,
        mert_layer=args.mert_layer,
        svm_c=args.svm_c,
        n_folds=args.n_folds,
        n_repeats=args.n_repeats,
    )
