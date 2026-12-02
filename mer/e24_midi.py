"""
E24: MIDI Symbolic Features + MERT + CLAP + BERT Multi-modal Fusion

Direct comparison with Panda et al. CMMR'2013 multi-modal experiment:
  - Panda: 61.1% F-measure on 193 clips (audio + lyrics + MIDI)
  - This: MERT-1024d + CLAP-512d + MIDI-60d + BERT-768d on 190 clips (187 with lyrics)

MIDI feature set (60-d, pretty_midi):
  Tempo/time, pitch statistics, note durations, melodic intervals,
  pitch class histogram (12), velocity/dynamics, polyphony,
  harmonic (Krumhansl-Schmuckler mode score), rhythm/articulation

Dataset: 190 clips with MIDI files (903 → quality filter → 857 → intersect MIDI → 190).
  The lyrics-bearing branches (SVM_LYRICS, LATE_FUSION_ALL, FULL_FUSION) score on the
  MIDI ∩ lyrics intersection instead: 187 clips. Two populations in one run — do not
  subtract across them. (196 / 193 are the pre-quality-filter counts.)
  Audio matching: MIDIs/{subcat}/{id}.mid <-> Audio/Cluster N/{subcat}/{id}.mp3
  Lyrics overlap checked at runtime; BERT models run on MIDI-lyrics intersection.

Models (Stratified 5-Fold CV):
  SVM_MIDI         -- 60-d MIDI symbolic only        [Panda ablation]
  SVM_AUDIO        -- MERT+CLAP 1536-d               [neural baseline on MIDI subset]
  EARLY_FUSION_AM  -- MERT+CLAP+MIDI 1596-d          [audio + melodic]
  LATE_FUSION_AM   -- avg(p_audio, p_midi)
  WEIGHTED_FUSION  -- alpha*p_audio+(1-alpha)*p_midi, alpha tuned on val per fold
  SVM_LYRICS       -- BERT lyrics only               [MIDI-lyrics intersection]
  FULL_FUSION      -- MERT+CLAP+MIDI+BERT 2364-d     [main: vs Panda 61.1%]
  LATE_FUSION_ALL  -- avg(p_audio, p_midi, p_lyrics)  [3-way late fusion]

Reference:
  Panda'2013 multi-modal = 61.1% (193 clips)

Runtime: ~35-50 min on Kaggle T4
Requires: pip install pretty_midi sentence-transformers transformers torch torchaudio
"""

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
    AUDIO_DIR, LYRICS_DIR, MIDI_DIR, SAMPLE_RATE,
    NUM_CLASSES, N_FOLDS, RANDOM_SEED,
    RESULTS_DIR, CHECKPOINT_DIR,
    MERT_LAYER, MERT_BATCH_SIZE,
)
from utils.data_loader import (
    load_audio_dataset, setup_approach_logging, teardown_approach_logging,
)
from utils.result_utils import (
    aggregate_fold_results, build_result_entry,
    serialize_and_save_results, save_partial_results, visualize_after_training, visualize_comparison,
)
from preprocessing.audio_preprocessing import filter_dataset_by_quality
from feature_extraction.midi_features import (
    load_midi_dataset, extract_midi_batch, N_MIDI_FEATURES, _SUBCAT_TO_CLUSTER,
)
from feature_extraction.mert_extractor import extract_mert_batch, release_mert
from feature_extraction.clap_extractor import extract_clap_batch, release_clap, CLAP_PRIMARY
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

CLASS_NAMES      = ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]
CLAP_BATCH       = 16
SVM_C            = 5.0
AUDIO_EXTS       = (".mp3", ".wav", ".flac", ".ogg")

MODEL_NAMES_AUDIO = [
    "SVM_MIDI", "SVM_AUDIO",
    "EARLY_FUSION_AM", "LATE_FUSION_AM", "WEIGHTED_FUSION",
]
MODEL_NAMES_LYRICS = ["SVM_LYRICS", "FULL_FUSION", "LATE_FUSION_ALL"]
MODEL_NAMES_ALL    = MODEL_NAMES_AUDIO + MODEL_NAMES_LYRICS


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _svm(C=SVM_C):
    return SVC(
        kernel="rbf", C=C, gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=RANDOM_SEED,
    )


def _fold_metrics(y_true, y_pred):
    fm = compute_all_metrics(np.array(y_true), np.array(y_pred))
    rd = classification_report(
        y_true, y_pred, output_dict=True,
        labels=[0, 1, 2, 3, 4], target_names=CLASS_NAMES, zero_division=0,
    )
    fm["f1_per_class"] = {c: rd[c]["f1-score"] for c in CLASS_NAMES}
    return fm


# α of weighted fusion is selected on the inner validation split: utils/repro.select_alpha_inner

def _find_audio(audio_dir, subcat, stem):
    """Locate audio file for a MIDI clip by subcat + stem."""
    cluster = _SUBCAT_TO_CLUSTER.get(subcat)
    if cluster is None:
        return None
    base = os.path.join(audio_dir, f"Cluster {cluster}", subcat)
    for ext in AUDIO_EXTS:
        p = os.path.join(base, stem + ext)
        if os.path.isfile(p):
            return p
    return None


# ─────────────────────────────────────────────────────────────
# Checkpoint helpers — save/load heavy feature matrices
# ─────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def run_e24(
    audio_dir=AUDIO_DIR,
    lyrics_dir=LYRICS_DIR,
    midi_dir=MIDI_DIR,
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
    run_dir    = os.path.join(RESULTS_DIR, f"E24_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E24", run_dir)

    ckpt_dir = os.path.join(CHECKPOINT_DIR, "E24")
    os.makedirs(ckpt_dir, exist_ok=True)

    logger.info("=" * 70)
    logger.info("E24: MIDI Symbolic + MERT + CLAP + BERT Multi-modal Fusion")
    logger.info(f"MERT layer: {effective_layer} | CLAP: {clap_model} | SVM C={svm_c}")
    logger.info(f"BERT: {bert_model} | CV: {cv_desc}")
    logger.info(f"Ref: Panda'2013 multi-modal = 61.1% (193 clips)")
    logger.info(f"Checkpoint dir: {ckpt_dir}")
    logger.info("=" * 70)

    # ── 1. Load MIDI dataset & match to audio ──────────────────
    logger.info("\n--- Loading MIDI dataset ---")
    midi_paths_all, midi_labels_raw, stem_keys = load_midi_dataset(midi_dir)

    # Use actual paths returned by load_midi_dataset (handles both flat and nested layouts)
    midi_path_map = {sk: mp for sk, mp in zip(stem_keys, midi_paths_all)}

    audio_paths, midi_paths, y_labels_raw = [], [], []
    n_match_missing = 0
    for sk, lbl in zip(stem_keys, midi_labels_raw):
        subcat, stem = sk.split("/", 1)
        ap = _find_audio(audio_dir, subcat, stem)
        if ap is not None:
            audio_paths.append(ap)
            midi_paths.append(midi_path_map[sk])   # actual path, not reconstructed
            y_labels_raw.append(lbl - 1)    # 0-indexed
        else:
            n_match_missing += 1
            if n_match_missing <= 5:
                cluster = _SUBCAT_TO_CLUSTER.get(subcat, "?")
                tried = os.path.join(audio_dir, f"Cluster {cluster}", subcat, stem + ".mp3")
                logger.warning(f"  Audio not found for {sk!r}: tried {tried!r}")

    n_midi_total = len(midi_paths_all)
    logger.info(f"Matched {len(midi_paths)}/{n_midi_total} MIDI clips with audio "
                f"({n_match_missing} not found)")

    # ── 2. Quality filter on the WHOLE dataset, then intersection with the MIDI set ──
    # The filter must run on all 903 clips, not only on the ~196 clips with MIDI:
    # the RMS threshold is the 5th percentile of the set passed in, so filtering
    # a subset would give another threshold and wrongly remove ~5% of the clips. This keeps E24 on
    # the same 857-clip population as the other configurations.
    logger.info("\n--- Audio quality filter (whole dataset) ---")
    t0 = time.time()
    all_paths, all_labels = load_audio_dataset(audio_dir)
    kept_paths, _, _, kept_audio = filter_dataset_by_quality(
        all_paths, all_labels, return_audio=True
    )
    kept_index = {os.path.abspath(p): i for i, p in enumerate(kept_paths)}
    logger.info(f"After the quality filter: {len(kept_paths)}/{len(all_paths)} clips")

    keep_pairs = [
        (i, kept_index[os.path.abspath(ap)])
        for i, ap in enumerate(audio_paths)
        if os.path.abspath(ap) in kept_index
    ]
    n_dropped = len(audio_paths) - len(keep_pairs)
    if n_dropped:
        logger.info(f"Removed {n_dropped} MIDI clips that fail the quality filter")

    valid_idx = [i for i, _ in keep_pairs]
    midi_paths = [midi_paths[i] for i in valid_idx]
    audio_paths = [audio_paths[i] for i in valid_idx]
    y_labels = np.array([y_labels_raw[i] for i in valid_idx], dtype=np.int64)
    X_audio  = np.array([kept_audio[j] for _, j in keep_pairs], dtype=np.float32)
    del kept_audio
    n = len(y_labels)
    logger.info(f"Audio ready in {(time.time()-t0)/60:.1f} min")

    dist = dict(sorted(Counter(y_labels.tolist()).items()))
    logger.info(f"Dataset: {n} clips | dist={dist} | loaded in {(time.time()-t0)/60:.1f} min")

    if n == 0:
        logger.error(
            f"No valid clips available for E24.\n"
            f"  MIDI dir   : {midi_dir}\n"
            f"  MIDI files : {n_midi_total}\n"
            f"  Audio match: {len(audio_paths)}/{n_midi_total} "
            f"(check Audio/Cluster N/subcat/ structure)\n"
            f"  Audio load : {len(X_audio)}/{len(audio_paths)} succeeded"
        )
        teardown_approach_logging(log_handler)
        return {}

    # ── 3. MIDI features (60-d) — checkpoint ───────────────────
    logger.info(f"\n--- Extracting MIDI features ({N_MIDI_FEATURES}-d) ---")
    X_midi = _ckpt_load("X_midi", ckpt_dir)
    if X_midi is None or X_midi.shape[0] != n:
        t0 = time.time()
        X_midi = extract_midi_batch(midi_paths)
        _ckpt_save(X_midi, "X_midi", ckpt_dir)
        logger.info(f"MIDI done: {X_midi.shape} in {(time.time()-t0)/60:.1f} min")
    logger.info(f"  non-zero: {(X_midi.sum(axis=1) != 0).sum()}/{n}")

    # ── 4. MERT embeddings (1024-d) — checkpoint ───────────────
    logger.info("\n--- Extracting MERT embeddings (1024-d) ---")
    X_mert = _ckpt_load("X_mert", ckpt_dir)
    if X_mert is None or X_mert.shape[0] != n:
        t0 = time.time()
        X_mert = extract_mert_batch(
            X_audio, sr=SAMPLE_RATE,
            layer=effective_layer, batch_size=MERT_BATCH_SIZE,
        )
        _ckpt_save(X_mert, "X_mert", ckpt_dir)
        logger.info(f"MERT done: {X_mert.shape} in {(time.time()-t0)/60:.1f} min")
    release_mert()

    # ── 5. CLAP embeddings (512-d) — checkpoint ────────────────
    logger.info(f"\n--- Extracting CLAP embeddings (512-d) [{clap_model}] ---")
    X_clap = _ckpt_load("X_clap", ckpt_dir)
    if X_clap is None or X_clap.shape[0] != n:
        t0 = time.time()
        X_clap = extract_clap_batch(
            X_audio, sr=SAMPLE_RATE,
            batch_size=CLAP_BATCH, model_name=clap_model,
        )
        _ckpt_save(X_clap, "X_clap", ckpt_dir)
        logger.info(f"CLAP done: {X_clap.shape} in {(time.time()-t0)/60:.1f} min")
    release_clap()

    # Free audio RAM after all extractions
    del X_audio

    # ── 6. Lyrics matching + BERT (optional) ───────────────────
    logger.info("\n--- Matching lyrics ---")
    lyrics_map = _build_lyrics_map(lyrics_dir)
    # Match by file stem (e.g. "004") — same as E22
    audio_basenames = [os.path.basename(p) for p in audio_paths]
    matched_idx, lyrics_texts = _match_lyrics(audio_basenames, lyrics_map)
    logger.info(f"Lyrics matched: {len(matched_idx)}/{n} clips")

    has_lyrics = len(matched_idx) >= 10
    X_bert       = None
    bert_dim     = 0
    bert_indices = None
    loaded_bert  = ""
    if has_lyrics:
        logger.info("\n--- Encoding lyrics with Sentence-BERT ---")
        X_bert_cached = _ckpt_load("X_bert", ckpt_dir)
        if X_bert_cached is not None and X_bert_cached.shape[0] == len(matched_idx):
            X_bert = X_bert_cached
            loaded_bert = bert_model + " (from checkpoint)"
        else:
            t0 = time.time()
            X_bert, loaded_bert = extract_bert_embeddings(
                lyrics_texts, bert_model, BERT_BATCH,
            )
            _ckpt_save(X_bert, "X_bert", ckpt_dir)
            np.save(os.path.join(ckpt_dir, "bert_indices.npy"),
                    np.array(matched_idx, dtype=np.int64))
            logger.info(f"BERT done: {X_bert.shape} in {(time.time()-t0)/60:.1f} min")
        bert_dim     = X_bert.shape[1]
        bert_indices = np.array(matched_idx, dtype=np.int64)
        logger.info(f"BERT model: {loaded_bert} | bert_dim={bert_dim}")
    else:
        logger.warning("Fewer than 10 lyrics matches — skipping BERT models")

    # ── 7. Build feature matrices ──────────────────────────────
    X_audio_cat = np.concatenate([X_mert, X_clap], axis=1)          # 1536-d
    X_am        = np.concatenate([X_mert, X_clap, X_midi], axis=1)  # 1596-d

    logger.info(
        f"\nFeature dimensions:\n"
        f"  MIDI:           {X_midi.shape[1]}-d\n"
        f"  MERT:           {X_mert.shape[1]}-d\n"
        f"  CLAP:           {X_clap.shape[1]}-d\n"
        f"  SVM_AUDIO:      {X_audio_cat.shape[1]}-d\n"
        f"  EARLY_FUSION_AM:{X_am.shape[1]}-d"
    )
    if has_lyrics:
        logger.info(f"  BERT:           {bert_dim}-d")
        logger.info(f"  FULL_FUSION:    {X_am.shape[1] + bert_dim}-d  (MIDI subset with lyrics)")

    dataset_stats = {
        "total_midi_clips":  n_midi_total,
        "audio_matched":     len(audio_paths) + n_dropped,
        "quality_dropped":   n_dropped,
        "matched_clips":     n,
        "lyrics_matched":    len(matched_idx) if has_lyrics else 0,
        "class_distribution": {str(k): int(v) for k, v in dist.items()},
        "bert_model":        loaded_bert,
        "bert_dim":          int(bert_dim),
        "mert_dim":          int(X_mert.shape[1]),
        "clap_dim":          int(X_clap.shape[1]),
        "midi_dim":          int(X_midi.shape[1]),
        "clap_model":        clap_model,
        "mert_layer":        str(effective_layer),
        "svm_c":             svm_c,
        "n_folds":           n_folds,
        "n_repeats":         n_repeats,
        "n_total_folds":     n_total_folds,
    }

    # ── 8. Cross-validation ────────────────────────────────────
    model_names  = MODEL_NAMES_ALL if has_lyrics else MODEL_NAMES_AUDIO
    fold_results = {m: [] for m in model_names}
    y_true_all   = {m: [] for m in model_names}
    y_pred_all   = {m: [] for m in model_names}
    alpha_log    = []
    alpha_iv_acc, alpha_iv_n = [], []  # accuracy and size of the inner validation split during the α search

    t_total = time.time()

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_am, y_labels)):
        logger.info(f"\n{'='*60}\nFOLD {fold+1}/{n_total_folds}\n{'='*60}")
        y_tr, y_va = y_labels[tr_idx], y_labels[va_idx]

        def _scale(X):
            sc = StandardScaler()
            return sc.fit_transform(X[tr_idx]), sc.transform(X[va_idx])

        Xtr_midi, Xva_midi = _scale(X_midi)
        Xtr_aud,  Xva_aud  = _scale(X_audio_cat)
        Xtr_am,   Xva_am   = _scale(X_am)

        preds = {}

        clf = _svm(svm_c)
        clf.fit(Xtr_midi, y_tr)
        preds["SVM_MIDI"] = clf.predict_proba(Xva_midi)

        clf = _svm(svm_c)
        clf.fit(Xtr_aud, y_tr)
        preds["SVM_AUDIO"] = clf.predict_proba(Xva_aud)

        clf = _svm(svm_c)
        clf.fit(Xtr_am, y_tr)
        preds["EARLY_FUSION_AM"] = clf.predict_proba(Xva_am)

        preds["LATE_FUSION_AM"] = (preds["SVM_AUDIO"] + preds["SVM_MIDI"]) / 2.0

        # α searched on the inner validation split of the training portion, not on the test fold
        set_global_seed(RANDOM_SEED + fold)
        best_a, best_acc, _n_iv = select_alpha_inner(
            [X_audio_cat], [X_midi], y_labels, tr_idx, fold, lambda: _svm(svm_c))
        alpha_log.append(best_a)
        alpha_iv_acc.append(best_acc)
        alpha_iv_n.append(_n_iv)
        preds["WEIGHTED_FUSION"] = (
            best_a * preds["SVM_AUDIO"] + (1.0 - best_a) * preds["SVM_MIDI"]
        )
        logger.info(f"  WEIGHTED_FUSION best alpha={best_a:.2f} (val_acc={best_acc:.4f})")

        for m in MODEL_NAMES_AUDIO:
            y_pred = preds[m].argmax(axis=1)
            fold_results[m].append(_fold_metrics(y_va, y_pred))
            y_true_all[m].extend(y_va.tolist())
            y_pred_all[m].extend(y_pred.tolist())
            logger.info(
                f"  {m:<20}: Acc={fold_results[m][-1]['accuracy']:.4f} "
                f"| F1w={fold_results[m][-1]['f1_weighted']:.4f}"
            )

        # ── Lyrics-subset models ────────────────────────────────
        if has_lyrics:
            va_l = np.intersect1d(va_idx, bert_indices)
            tr_l = np.intersect1d(tr_idx, bert_indices)

            if len(va_l) < 3 or len(tr_l) < 5:
                logger.warning(
                    f"  Fold {fold+1}: too few lyrics clips "
                    f"(tr={len(tr_l)}, va={len(va_l)}) — skipping BERT models"
                )
                for m in MODEL_NAMES_LYRICS:
                    fold_results[m].append(None)
                continue

            bi_map = {int(gi): li for li, gi in enumerate(bert_indices)}
            tr_li  = np.array([bi_map[i] for i in tr_l])
            va_li  = np.array([bi_map[i] for i in va_l])
            y_tr_l = y_labels[tr_l]
            y_va_l = y_labels[va_l]

            sc_bert = StandardScaler()
            Xtr_bert = sc_bert.fit_transform(X_bert[tr_li])
            Xva_bert = sc_bert.transform(X_bert[va_li])

            clf = _svm(svm_c)
            clf.fit(Xtr_bert, y_tr_l)
            p_lyrics = clf.predict_proba(Xva_bert)

            X_full_tr_raw = np.concatenate([X_am[tr_l], X_bert[tr_li]], axis=1)
            X_full_va_raw = np.concatenate([X_am[va_l], X_bert[va_li]], axis=1)
            sc_full = StandardScaler()
            Xtr_full = sc_full.fit_transform(X_full_tr_raw)
            Xva_full = sc_full.transform(X_full_va_raw)

            clf = _svm(svm_c)
            clf.fit(Xtr_full, y_tr_l)
            p_full = clf.predict_proba(Xva_full)

            # 3-way late fusion: find p_audio & p_midi for lyrics-val subset
            va_l_pos = np.searchsorted(va_idx, va_l)
            p_audio_l = preds["SVM_AUDIO"][va_l_pos]
            p_midi_l  = preds["SVM_MIDI"][va_l_pos]
            p_late3   = (p_audio_l + p_midi_l + p_lyrics) / 3.0

            lyric_preds = {
                "SVM_LYRICS":    p_lyrics,
                "FULL_FUSION":   p_full,
                "LATE_FUSION_ALL": p_late3,
            }
            for m, p in lyric_preds.items():
                y_pred = p.argmax(axis=1)
                fold_results[m].append(_fold_metrics(y_va_l, y_pred))
                y_true_all[m].extend(y_va_l.tolist())
                y_pred_all[m].extend(y_pred.tolist())
                logger.info(
                    f"  {m:<20}: Acc={fold_results[m][-1]['accuracy']:.4f} "
                    f"| F1w={fold_results[m][-1]['f1_weighted']:.4f} "
                    f"(n_val={len(va_l)})"
                )

    elapsed = time.time() - t_total
    logger.info(f"\nTotal CV time: {elapsed/60:.1f} min")
    logger.info(f"WEIGHTED_FUSION alpha per fold: {[f'{a:.2f}' for a in alpha_log]}")
    logger.info(f"Mean alpha: {np.mean(alpha_log):.2f}")

    # ── 9. Aggregate, visualize, save ─────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("FINAL RESULTS")
    logger.info(f"  Reference: Panda'2013 multimodal (193 clips): 61.1% F-measure")
    logger.info("=" * 70)

    all_results = {}
    for m in model_names:
        valid_folds = [f for f in fold_results[m] if f is not None]
        if not valid_folds:
            logger.info(f"  {m}: no valid folds")
            continue
        mm = aggregate_fold_results(valid_folds)
        all_results[m] = build_result_entry(
            m, "midi_multimodal_fusion", valid_folds, mm,
            y_true_all[m], y_pred_all[m], [], elapsed,
        )
        save_partial_results(all_results, "E24", timestamp, results_dir=run_dir)
        logger.info(
            f"  {m:<22}: Acc={mm['accuracy_mean']:.4f}±{mm['accuracy_std']:.4f} "
            f"| F1w={mm['f1_weighted_mean']:.4f}  (n_folds={len(valid_folds)})"
        )
        visualize_after_training([], y_true_all[m], y_pred_all[m], m)

    visualize_comparison(all_results, [m for m in model_names if m in all_results])

    dataset_stats["alpha_per_fold"] = alpha_log
    dataset_stats["alpha_inner_val_acc_per_fold"] = alpha_iv_acc
    dataset_stats["alpha_inner_val_n_per_fold"] = alpha_iv_n
    dataset_stats["mean_alpha"]     = float(np.mean(alpha_log))

    serialize_and_save_results(
        all_results=all_results,
        approach_name="E24",
        timestamp=timestamp,
        extra_data={
            "dataset_stats": dataset_stats,
            "config": get_config_snapshot("E24", n_folds=n_folds, n_repeats=n_repeats),
        },
        results_dir=run_dir,
    )
    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_dir",  default=AUDIO_DIR)
    parser.add_argument("--lyrics_dir", default=LYRICS_DIR)
    parser.add_argument("--midi_dir",   default=MIDI_DIR)
    add_cv_args(parser)
    args = parser.parse_args()
    run_e24(
        audio_dir=args.audio_dir,
        lyrics_dir=args.lyrics_dir,
        midi_dir=args.midi_dir,
        n_folds=args.n_folds,
        n_repeats=args.n_repeats,
    )
