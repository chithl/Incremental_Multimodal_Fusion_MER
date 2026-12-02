"""
E22: Sentence-BERT Lyrics + MERT + CLAP Bi-modal Fusion

Paper reference:
  Malheiro et al. (MML2013) "Music Emotion Recognition from Lyrics: A Comparative Study"
  - Dataset: 764 clips (903 → 764 after lyrics intersection)
  - Audio only: 62.4% F-measure (11 handcrafted features, SVM)
  - Lyrics only: 44.2% F-measure (BOW tf-idf unigrams/bigrams/trigrams, SVM)
  - Bi-modal:   63.9% F-measure (ReliefF → 11 audio + 1 lyric unigram "babi")

This approach replaces:
  BOW tf-idf  →  Sentence-BERT (768-d dense, semantic context)
  11 handcrafted audio features  →  MERT-1024d + CLAP-512d

Lyrics encoder:
  sentence-transformers/all-mpnet-base-v2 (768-d). There is no fallback model: if it cannot be
  loaded the run stops, so a re-run never silently uses a different lyrics encoder.

Audio encoders:
  MERT-v1-330M frozen (1024-d) + laion/larger_clap_general (512-d)

Models evaluated (repeated stratified CV, 5 folds x 5 repetitions via 99_master_run.py):
  SVM_LYRICS      — SVM on BERT lyrics embeddings only
  SVM_AUDIO       — SVM on MERT+CLAP concat (1536-d)
  EARLY_FUSION    — SVM on [MERT|CLAP|BERT] concat (2304-d)
  LATE_FUSION     — uniform avg(p_audio, p_lyrics)
  WEIGHTED_FUSION — α*p_audio + (1-α)*p_lyrics, α grid-searched on the inner validation
                    split of the training portion (the test fold is never used to choose α)

Dataset: 732 clips with both audio AND lyrics.
  903 → quality filter → 857 → intersect with lyrics → 732.
  (764 is the pre-quality-filter count; do not quote it as this run's population.)

Requires: pip install sentence-transformers
"""

import os
import re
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
    AUDIO_DIR, LYRICS_DIR, SAMPLE_RATE,
    NUM_CLASSES, N_FOLDS, RANDOM_SEED,
    RESULTS_DIR,
    MERT_LAYER, MERT_BATCH_SIZE,
    BERT_MODEL_ID, BERT_SOURCE,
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
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, select_alpha_inner

logger = logging.getLogger(__name__)

CLASS_NAMES  = ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]
CLAP_BATCH   = 16
BERT_BATCH   = 64
BERT_PRIMARY  = BERT_SOURCE       # local path if BERT_LOCAL_PATH is set, else the HF ID
MODEL_NAMES   = ["SVM_LYRICS", "SVM_AUDIO", "EARLY_FUSION", "LATE_FUSION", "WEIGHTED_FUSION"]


# ─────────────────────────────────────────────────────────────
# Lyrics utilities
# ─────────────────────────────────────────────────────────────

def _build_lyrics_map(lyrics_dir):
    """Walk LYRICS_DIR, return dict: stem → full text."""
    mapping = {}
    for root, _, files in os.walk(lyrics_dir):
        for fn in files:
            if fn.endswith(".txt"):
                stem = os.path.splitext(fn)[0]          # e.g. "001"
                path = os.path.join(root, fn)
                try:
                    with open(path, "r", encoding="utf-8", errors="ignore") as f:
                        mapping[stem] = f.read()
                except Exception as e:
                    logger.warning(f"Cannot read lyrics {path}: {e}")
    return mapping


def _clean_lyrics(text):
    """Strip section tags, punctuation noise, collapse whitespace."""
    text = re.sub(r"\[.*?\]", " ", text)                # [Chorus], [Verse 1], ...
    text = re.sub(r"[^a-zA-Z\s']", " ", text)           # keep letters + apostrophes
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text if text else "unknown"


def _match_lyrics(file_paths, lyrics_map):
    """Return (matched_indices, lyrics_texts) for clips that have lyrics."""
    matched_idx, texts = [], []
    for i, fp in enumerate(file_paths):
        stem = os.path.splitext(os.path.basename(fp))[0]
        if stem in lyrics_map:
            matched_idx.append(i)
            texts.append(_clean_lyrics(lyrics_map[stem]))
    return matched_idx, texts


# ─────────────────────────────────────────────────────────────
# BERT encoding
# ─────────────────────────────────────────────────────────────

def extract_bert_embeddings(texts, model_name=BERT_PRIMARY, batch_size=BERT_BATCH):
    """Encode list of strings with Sentence-BERT. Returns (embs, loaded_model_name).

    No fallback model: a loading error stops the run instead of silently switching encoder.
    """
    import os as _os
    from sentence_transformers import SentenceTransformer
    is_local = _os.path.isdir(model_name)
    logger.info(f"Loading Sentence-BERT: {model_name} {'(local)' if is_local else '(HuggingFace)'} ...")
    model = SentenceTransformer(model_name)
    embs = model.encode(
        texts, batch_size=batch_size,
        show_progress_bar=False, normalize_embeddings=False,
    )
    logger.info(f"BERT embeddings: {np.array(embs).shape} from {model_name}")
    return np.array(embs, dtype=np.float32), model_name


# ─────────────────────────────────────────────────────────────
# Per-fold helpers
# ─────────────────────────────────────────────────────────────

def _fold_metrics(y_true, y_pred):
    fm = compute_all_metrics(np.array(y_true), np.array(y_pred))
    rd = classification_report(
        y_true, y_pred, output_dict=True,
        labels=[0, 1, 2, 3, 4], target_names=CLASS_NAMES, zero_division=0,
    )
    fm["f1_per_class"] = {c: rd[c]["f1-score"] for c in CLASS_NAMES}
    return fm


# α of weighted fusion is selected on the inner validation split: utils/repro.select_alpha_inner

def _svm(C):
    return SVC(
        kernel="rbf", C=C, gamma="scale",
        probability=True, class_weight="balanced", random_state=RANDOM_SEED,
    )


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def run_e22(
    audio_dir=AUDIO_DIR,
    lyrics_dir=LYRICS_DIR,
    bert_model=BERT_PRIMARY,
    clap_model=CLAP_PRIMARY,
    mert_layer=None,
    svm_c=5.0,
    n_folds=N_FOLDS,
    n_repeats=1,
):
    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    effective_layer = MERT_LAYER if mert_layer is None else mert_layer

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir   = os.path.join(RESULTS_DIR, f"E22_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E22", run_dir)

    logger.info("=" * 70)
    logger.info("E22: Sentence-BERT Lyrics + MERT + CLAP Bi-modal Fusion")
    logger.info(f"BERT: {bert_model} | MERT layer: {effective_layer} | CLAP: {clap_model}")
    logger.info(f"SVM C={svm_c} | CV: {cv_desc}")
    logger.info("Ref: Malheiro et al. MML2013 → BOW replaced by Sentence-BERT")
    logger.info("=" * 70)

    # ── 0. Load & preprocess audio ────────────────────────────
    all_paths, all_labels = load_audio_dataset(audio_dir)
    all_paths, all_labels, _ = filter_dataset_by_quality(all_paths, all_labels)

    raw_audio, raw_paths, raw_labels = [], [], []
    for i, (fp, label) in enumerate(zip(all_paths, all_labels)):
        wav = preprocess_single_audio(fp)
        if wav is not None:
            raw_audio.append(wav)
            raw_paths.append(fp)
            raw_labels.append(label)
        if (i + 1) % 100 == 0:
            logger.info(f"Preprocessed {i+1}/{len(all_paths)}")

    # ── 1. Match with lyrics ──────────────────────────────────
    lyrics_map = _build_lyrics_map(lyrics_dir)
    logger.info(f"Lyrics map: {len(lyrics_map)} files found in {lyrics_dir}")

    matched_idx, lyrics_texts = _match_lyrics(raw_paths, lyrics_map)
    logger.info(
        f"Matched {len(matched_idx)}/{len(raw_paths)} audio clips with lyrics "
        f"({len(raw_paths) - len(matched_idx)} excluded — no lyrics)"
    )

    X_audio_matched = np.array([raw_audio[i] for i in matched_idx], dtype=np.float32)
    y_labels        = np.array([raw_labels[i] for i in matched_idx])
    if y_labels.min() == 1:
        y_labels -= 1

    n_samples = len(y_labels)
    dist = dict(sorted(Counter(y_labels.tolist()).items()))
    logger.info(f"Dataset after lyrics match: {n_samples} clips | dist={dist}")

    # ── 2. Sentence-BERT lyrics embeddings ───────────────────
    logger.info("\nEncoding lyrics with Sentence-BERT ...")
    t0 = time.time()
    X_bert, loaded_bert = extract_bert_embeddings(lyrics_texts, bert_model, BERT_BATCH)
    bert_dim = X_bert.shape[1]
    logger.info(f"BERT done: {X_bert.shape} in {(time.time()-t0)/60:.1f} min")

    # ── 3. MERT embeddings (1024-d) ───────────────────────────
    logger.info("\nExtracting MERT embeddings ...")
    t0 = time.time()
    X_mert = extract_mert_batch(
        X_audio_matched, sr=SAMPLE_RATE, layer=effective_layer,
        batch_size=MERT_BATCH_SIZE,
    )
    logger.info(f"MERT done: {X_mert.shape} in {(time.time()-t0)/60:.1f} min")
    release_mert()

    # ── 4. CLAP embeddings (512-d) ────────────────────────────
    logger.info("\nExtracting CLAP embeddings ...")
    t0 = time.time()
    X_clap = extract_clap_batch(
        X_audio_matched, sr=SAMPLE_RATE, batch_size=CLAP_BATCH, model_name=clap_model,
    )
    logger.info(f"CLAP done: {X_clap.shape} in {(time.time()-t0)/60:.1f} min")
    release_clap()

    # ── 5. Build feature matrices ─────────────────────────────
    X_audio_concat = np.concatenate([X_mert, X_clap], axis=1)    # 1536-d
    X_early        = np.concatenate([X_mert, X_clap, X_bert], axis=1)  # 2304-d (or 2048-d)
    logger.info(
        f"Features: MERT={X_mert.shape[1]} | CLAP={X_clap.shape[1]} | "
        f"BERT={bert_dim} | Audio-concat={X_audio_concat.shape[1]} | Early={X_early.shape[1]}"
    )

    dataset_stats = {
        "total_clips": len(raw_paths),
        "lyrics_matched": n_samples,
        "lyrics_excluded": len(raw_paths) - n_samples,
        "class_distribution": {str(k): int(v) for k, v in dist.items()},
        "bert_model": loaded_bert,
        "bert_dim": int(bert_dim),
        "mert_dim": int(X_mert.shape[1]),
        "clap_dim": int(X_clap.shape[1]),
        "clap_model": clap_model,
        "mert_layer": str(effective_layer),
        "svm_c": svm_c,
        "n_folds": n_folds,
        "n_repeats": n_repeats,
        "n_total_folds": n_total_folds,
    }

    # ── 6. Cross-validation ───────────────────────────────────
    fold_results = {m: [] for m in MODEL_NAMES}
    y_true_all   = {m: [] for m in MODEL_NAMES}
    y_pred_all   = {m: [] for m in MODEL_NAMES}
    alpha_log    = []   # best α per fold for WEIGHTED_FUSION
    alpha_iv_acc, alpha_iv_n = [], []  # accuracy and size of the inner validation split during the α search

    t_total = time.time()
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_early, y_labels)):
        logger.info(f"\n{'='*60}\nFOLD {fold+1}/{n_total_folds}\n{'='*60}")

        y_tr, y_va = y_labels[tr_idx], y_labels[va_idx]

        def _scale_fit(X):
            sc = StandardScaler()
            return sc.fit_transform(X[tr_idx]), sc.transform(X[va_idx])

        Xtr_bert,  Xva_bert  = _scale_fit(X_bert)
        Xtr_audio, Xva_audio = _scale_fit(X_audio_concat)
        Xtr_early, Xva_early = _scale_fit(X_early)

        # ── 6a. SVM_LYRICS ────────────────────────────────────
        clf_lyrics = _svm(svm_c)
        clf_lyrics.fit(Xtr_bert, y_tr)
        p_lyrics = clf_lyrics.predict_proba(Xva_bert)
        y_pred_lyrics = p_lyrics.argmax(axis=1)
        fm = _fold_metrics(y_va, y_pred_lyrics)
        fold_results["SVM_LYRICS"].append(fm)
        y_true_all["SVM_LYRICS"].extend(y_va.tolist())
        y_pred_all["SVM_LYRICS"].extend(y_pred_lyrics.tolist())
        logger.info(f"  SVM_LYRICS:     Acc={fm['accuracy']:.4f} | F1w={fm['f1_weighted']:.4f}")

        # ── 6b. SVM_AUDIO ─────────────────────────────────────
        clf_audio = _svm(svm_c)
        clf_audio.fit(Xtr_audio, y_tr)
        p_audio = clf_audio.predict_proba(Xva_audio)
        y_pred_audio = p_audio.argmax(axis=1)
        fm = _fold_metrics(y_va, y_pred_audio)
        fold_results["SVM_AUDIO"].append(fm)
        y_true_all["SVM_AUDIO"].extend(y_va.tolist())
        y_pred_all["SVM_AUDIO"].extend(y_pred_audio.tolist())
        logger.info(f"  SVM_AUDIO:      Acc={fm['accuracy']:.4f} | F1w={fm['f1_weighted']:.4f}")

        # ── 6c. EARLY_FUSION ──────────────────────────────────
        clf_early = _svm(svm_c)
        clf_early.fit(Xtr_early, y_tr)
        p_early = clf_early.predict_proba(Xva_early)
        y_pred_early = p_early.argmax(axis=1)
        fm = _fold_metrics(y_va, y_pred_early)
        fold_results["EARLY_FUSION"].append(fm)
        y_true_all["EARLY_FUSION"].extend(y_va.tolist())
        y_pred_all["EARLY_FUSION"].extend(y_pred_early.tolist())
        logger.info(f"  EARLY_FUSION:   Acc={fm['accuracy']:.4f} | F1w={fm['f1_weighted']:.4f}")

        # ── 6d. LATE_FUSION (uniform avg) ─────────────────────
        p_late = (p_audio + p_lyrics) / 2.0
        y_pred_late = p_late.argmax(axis=1)
        fm = _fold_metrics(y_va, y_pred_late)
        fold_results["LATE_FUSION"].append(fm)
        y_true_all["LATE_FUSION"].extend(y_va.tolist())
        y_pred_all["LATE_FUSION"].extend(y_pred_late.tolist())
        logger.info(f"  LATE_FUSION:    Acc={fm['accuracy']:.4f} | F1w={fm['f1_weighted']:.4f}")

        # ── 6e. WEIGHTED_FUSION (grid-searched α on val) ──────
        # α searched on the inner validation split of the training portion, not on the test fold
        set_global_seed(RANDOM_SEED + fold)
        best_a, best_acc, _n_iv = select_alpha_inner(
            [X_audio_concat], [X_bert], y_labels, tr_idx, fold, lambda: _svm(svm_c))
        alpha_log.append(best_a)
        alpha_iv_acc.append(best_acc)
        alpha_iv_n.append(_n_iv)
        p_weighted = best_a * p_audio + (1.0 - best_a) * p_lyrics
        y_pred_weighted = p_weighted.argmax(axis=1)
        fm = _fold_metrics(y_va, y_pred_weighted)
        fold_results["WEIGHTED_FUSION"].append(fm)
        y_true_all["WEIGHTED_FUSION"].extend(y_va.tolist())
        y_pred_all["WEIGHTED_FUSION"].extend(y_pred_weighted.tolist())
        logger.info(
            f"  WEIGHTED_FUSION: Acc={fm['accuracy']:.4f} | F1w={fm['f1_weighted']:.4f} "
            f"| α={best_a:.2f} (val-tuned)"
        )

    elapsed = time.time() - t_total

    # ── 7. Aggregate & report ─────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("FINAL RESULTS")
    logger.info(f"  alpha per fold (WEIGHTED_FUSION): {[f'{a:.2f}' for a in alpha_log]}")
    logger.info(f"  mean alpha = {np.mean(alpha_log):.2f}")
    logger.info("=" * 70)

    conditions = {
        "SVM_LYRICS":      "lyrics_bert",
        "SVM_AUDIO":       "audio_mert_clap",
        "EARLY_FUSION":    "early_fusion",
        "LATE_FUSION":     "late_fusion_uniform",
        "WEIGHTED_FUSION": "late_fusion_weighted",
    }

    all_results = {}
    for m in MODEL_NAMES:
        mm = aggregate_fold_results(fold_results[m])
        all_results[m] = build_result_entry(
            m, conditions[m], fold_results[m], mm,
            y_true_all[m], y_pred_all[m], [], elapsed,
        )
        save_partial_results(all_results, "E22", timestamp, results_dir=run_dir)
        logger.info(
            f"{m:<20} Acc={mm['accuracy_mean']:.4f}±{mm['accuracy_std']:.4f} "
            f"| F1w={mm['f1_weighted_mean']:.4f}"
        )
        visualize_after_training([], y_true_all[m], y_pred_all[m], m)

    visualize_comparison(all_results, MODEL_NAMES)

    extra = {
        "dataset_stats": dataset_stats,
        "alpha_per_fold": alpha_log,
        "alpha_inner_val_acc_per_fold": alpha_iv_acc,
        "alpha_inner_val_n_per_fold": alpha_iv_n,
        "mean_alpha": float(np.mean(alpha_log)),
        "config": get_config_snapshot("E22", n_folds=n_folds, n_repeats=n_repeats),
    }
    serialize_and_save_results(
        all_results=all_results,
        approach_name="E22",
        timestamp=timestamp,
        extra_data=extra,
        results_dir=run_dir,
    )
    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E22: Sentence-BERT Lyrics + MERT + CLAP Bi-modal",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python e22_audio_lyrics.py
  python e22_audio_lyrics.py --svm_c 10
  python e22_audio_lyrics.py --bert_model sentence-transformers/all-MiniLM-L6-v2
  python e22_audio_lyrics.py --n_repeats 5
        """,
    )
    parser.add_argument("--audio_dir",   default=AUDIO_DIR)
    parser.add_argument("--lyrics_dir",  default=LYRICS_DIR)
    parser.add_argument("--bert_model",  default=BERT_PRIMARY)
    parser.add_argument("--clap_model",  default=CLAP_PRIMARY)
    parser.add_argument("--mert_layer",  default=None)
    parser.add_argument("--svm_c", type=float, default=5.0)
    add_cv_args(parser)
    args = parser.parse_args()
    run_e22(
        audio_dir=args.audio_dir,
        lyrics_dir=args.lyrics_dir,
        bert_model=args.bert_model,
        clap_model=args.clap_model,
        mert_layer=args.mert_layer,
        svm_c=args.svm_c,
        n_folds=args.n_folds,
        n_repeats=args.n_repeats,
    )
