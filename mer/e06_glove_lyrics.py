"""
E6 Runner: Lyrics Text-based Music Emotion Recognition.
Pipeline: Lyrics (.txt) → Tokenize → GloVe Embedding → FC / CNN_1D
Evaluation: Stratified 5-Fold CV (no augmentation for text).

Note: E6 uses only the clips with lyrics: 903 → audio quality filter → 857 →
      intersection with the clips with lyrics → **732 clips** (same population as E22/E23).
      764 is the number of clips with lyrics BEFORE the quality filter.
      No audio augmentation is applied to text data.
      Comparison: only the Baseline condition (text is not augmented).

Usage:
    python e06_glove_lyrics.py --data_dir /path/to/mirex/audio --lyrics_dir /path/to/mirex/lyrics

Ref:
- GloVe: https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip
- Panda et al. (2013): lyrics features (27 features via JLyrics, Synesketch) on the 193 songs of MIREX MM.
"""

import os
import sys
import argparse
import numpy as np
import logging
import json
import time
from datetime import datetime

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import (
    get_config_snapshot,
    DATA_DIR,
    AUDIO_DIR,
    LYRICS_DIR,
    NUM_CLASSES,
    N_FOLDS,
    RANDOM_SEED,
    BATCH_SIZE,
    EPOCHS,
    RESULTS_DIR,
    GLOVE_EMBEDDING_DIM,
    GLOVE_PATH,
    TEXT_TRAINABLE_EMBEDDING,
)
from utils.data_loader import (
    load_lyrics_dataset,
    load_audio_dataset,
    setup_approach_logging,
    teardown_approach_logging,
)
from preprocessing.audio_preprocessing import filter_dataset_by_quality
from utils.result_utils import (
    aggregate_fold_results,
    build_result_entry,
    serialize_and_save_results, save_partial_results,
    visualize_after_training,
    visualize_comparison,
)
from feature_extraction.lyrics_embedding import (
    find_lyrics_for_audio,
    load_and_preprocess_lyrics,
    fit_lyrics_vocab,
    transform_lyrics_tokens,
)
from models.fc_text_model import build_fc_text_model
from models.cnn1d_model import build_cnn1d_text_model
from training.trainer import get_callbacks, compute_balanced_class_weights
from evaluation.metrics import compute_all_metrics
from sklearn.metrics import classification_report
from evaluation.visualization import set_run_dir
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, inner_val_split

logger = logging.getLogger(__name__)


def run_e06(audio_dir: str, lyrics_dir: str, glove_path: str = GLOVE_PATH, n_folds=N_FOLDS, n_repeats=1):
    """
    Runs the whole E6 pipeline.
    Lyrics → GloVe → FC / CNN_1D.
    """
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from sklearn.model_selection import StratifiedKFold

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"E6_{timestamp}")
    set_run_dir(run_dir)

    # Logging to a file in run_dir
    log_handler = setup_approach_logging("E6", run_dir)

    # ============================================================
    # 1. LOAD & MATCH AUDIO-LYRICS
    # ============================================================
    logger.info("=" * 60)
    logger.info("E6: LYRICS TEXT CLASSIFICATION")
    logger.info("=" * 60)

    # Reuse the shared load_audio_dataset (from data_loader.py)
    audio_paths, audio_labels = load_audio_dataset(audio_dir)
    n_audio_raw = len(audio_paths)

    # Audio quality filter before matching lyrics — E6 does not use the waveform,
    # but must filter to share the SAME population as the audio approaches (857 clips
    # instead of 903). Otherwise the lyrics set of E6 would be wider than E22/E23 and the two
    # could not be compared directly.
    audio_paths, audio_labels, _ = filter_dataset_by_quality(audio_paths, audio_labels)
    logger.info(f"After the quality filter: {len(audio_paths)}/{n_audio_raw} clips")

    # Match audio with lyrics
    matched_audio, matched_lyrics, matched_labels = find_lyrics_for_audio(
        audio_paths, audio_labels, lyrics_dir
    )

    logger.info(f"Total audio: {n_audio_raw} (after filter: {len(audio_paths)})")
    logger.info(f"Total lyrics: {len(matched_lyrics)}")

    if len(matched_lyrics) == 0:
        logger.error("No lyrics found. Check lyrics_dir.")
        teardown_approach_logging(log_handler)
        return None

    # ============================================================
    # 2. TOKENIZE LYRICS (stateless per file — safe to do once)
    # ============================================================
    logger.info("\nTokenizing lyrics...")
    all_tokens, valid_indices = load_and_preprocess_lyrics(matched_lyrics)
    valid_labels = [matched_labels[i] for i in valid_indices]
    y = np.array(valid_labels)

    # Convert labels to 0-indexed
    if y.min() == 1:
        y = y - 1

    logger.info(f"Valid lyrics: {len(all_tokens)}, y shape: {y.shape}")

    # Check the class distribution
    from collections import Counter

    dist = Counter(y)
    logger.info(f"Class distribution: {dict(sorted(dist.items()))}")

    # ============================================================
    # 3. CROSS-VALIDATION (vocab/max_length/embedding matrix fitted SEPARATELY
    #    in every fold, on the training portion only — no leakage)
    # ============================================================
    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    condition = "baseline"
    model_names = ["FC_Lyrics", "CNN1D_Lyrics"]

    fold_results = {name: [] for name in model_names}
    all_y_true = {name: [] for name in model_names}
    all_y_pred = {name: [] for name in model_names}
    all_histories = {name: [] for name in model_names}
    training_time = {name: 0.0 for name in model_names}
    fold_vocab_sizes = []
    fold_max_lengths = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.arange(len(y)), y)):
        logger.info(f"\n--- Fold {fold + 1}/{n_total_folds} ---")

        # seed per fold + validation split INSIDE the training portion
        set_global_seed(RANDOM_SEED + fold)
        fit_idx, iv_idx = inner_val_split(train_idx, y, fold)
        train_tokens = [all_tokens[i] for i in fit_idx]
        val_tokens = [all_tokens[i] for i in val_idx]
        iv_tokens = [all_tokens[i] for i in iv_idx]
        y_train, y_val = y[fit_idx], y[val_idx]
        y_iv = y[iv_idx]

        # Fit vocab/max_length/embedding matrix ONLY on the training fold
        vocab_fit = fit_lyrics_vocab(train_tokens, glove_path=glove_path)
        word_to_idx = vocab_fit["word_to_idx"]
        embedding_matrix = vocab_fit["embedding_matrix"]
        vocab_size = vocab_fit["vocab_size"]
        max_length = vocab_fit["max_length"]
        fold_vocab_sizes.append(vocab_size)
        fold_max_lengths.append(max_length)

        X_train = transform_lyrics_tokens(train_tokens, word_to_idx, max_length)
        X_val = transform_lyrics_tokens(val_tokens, word_to_idx, max_length)
        X_iv = transform_lyrics_tokens(iv_tokens, word_to_idx, max_length)

        logger.info(f"Vocab size: {vocab_size}, Max length: {max_length}")
        logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}")

        fold_model_builders = {
            "FC_Lyrics": lambda: build_fc_text_model(
                vocab_size=vocab_size,
                embedding_dim=GLOVE_EMBEDDING_DIM,
                max_length=max_length,
                embedding_matrix=embedding_matrix,
                trainable_embedding=TEXT_TRAINABLE_EMBEDDING,
            ),
            "CNN1D_Lyrics": lambda: build_cnn1d_text_model(
                vocab_size=vocab_size,
                embedding_dim=GLOVE_EMBEDDING_DIM,
                max_length=max_length,
                embedding_matrix=embedding_matrix,
                trainable_embedding=TEXT_TRAINABLE_EMBEDDING,
            ),
        }

        # Class weights (the lyrics subset may be imbalanced)
        class_weights = compute_balanced_class_weights(y_train)

        # One-hot
        y_train_cat = to_categorical(y_train, NUM_CLASSES)
        y_iv_cat = to_categorical(y_iv, NUM_CLASSES)

        for model_name, builder in fold_model_builders.items():
            logger.info(f"\n{'='*60}")
            logger.info(f"MODEL: {model_name} | CONDITION: {condition} | Fold {fold + 1}")
            logger.info(f"{'='*60}")

            model = builder()
            callbacks = get_callbacks(fold, f"{model_name}_{condition}")

            t0 = time.time()
            history = model.fit(
                X_train,
                y_train_cat,
                validation_data=(X_iv, y_iv_cat),   # inner validation set
                batch_size=BATCH_SIZE,
                epochs=EPOCHS,
                callbacks=callbacks,
                class_weight=class_weights,
                verbose=1,
            )
            training_time[model_name] += time.time() - t0

            all_histories[model_name].append(history.history)

            # Predict
            y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
            all_y_true[model_name].extend(y_val.tolist())
            all_y_pred[model_name].extend(y_pred.tolist())

            # Metrics
            fold_metrics = compute_all_metrics(y_val, y_pred)
            report_dict = classification_report(
                y_val, y_pred, output_dict=True,
                labels=[0, 1, 2, 3, 4],
                target_names=["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"],
                zero_division=0,
            )
            fold_metrics["f1_per_class"] = {
                "Dynamic":  report_dict["Dynamic"]["f1-score"],
                "Happy":    report_dict["Happy"]["f1-score"],
                "Sad":      report_dict["Sad"]["f1-score"],
                "Relaxing": report_dict["Relaxing"]["f1-score"],
                "Anxious":  report_dict["Anxious"]["f1-score"],
            }
            fold_results[model_name].append(fold_metrics)
            logger.info(
                f"Fold {fold + 1} {model_name}: Acc={fold_metrics['accuracy']:.4f}, "
                f"F1w={fold_metrics['f1_weighted']:.4f}, "
                f"F1m={fold_metrics['f1_macro']:.4f}"
            )

            del model
            tf.keras.backend.clear_session()

    # ============================================================
    # 4. AGGREGATE RESULTS PER MODEL
    # ============================================================
    all_results = {}
    for model_name in model_names:
        result_key = f"{model_name}_{condition}"
        mean_metrics = aggregate_fold_results(fold_results[model_name])

        all_results[result_key] = build_result_entry(
            model_name,
            condition,
            fold_results[model_name],
            mean_metrics,
            all_y_true[model_name],
            all_y_pred[model_name],
            all_histories[model_name],
            training_time[model_name],
        )
        save_partial_results(all_results, "E6", timestamp, results_dir=run_dir)

        logger.info(f"\n{'='*60}")
        logger.info(f"RESULTS {result_key}:")
        logger.info(
            f"  Accuracy: {mean_metrics['accuracy_mean']:.4f} "
            f"± {mean_metrics['accuracy_std']:.4f}"
        )
        logger.info(
            f"  F1 Weighted: {mean_metrics['f1_weighted_mean']:.4f} "
            f"± {mean_metrics['f1_weighted_std']:.4f}"
        )

        # Visualization
        visualize_after_training(
            all_histories[model_name], all_y_true[model_name], all_y_pred[model_name], result_key
        )

    token_lengths = [len(t) for t in all_tokens]
    dataset_stats = {
        "total_audio_raw": n_audio_raw,
        "audio_after_quality_filter": len(audio_paths),
        "total_lyrics": len(matched_lyrics),
        "valid_lyrics": len(all_tokens),
        "avg_token_length": float(np.mean(token_lengths)),
        "min_token_length": int(min(token_lengths)),
        "max_token_length": int(max(token_lengths)),
        "p95_token_length": float(np.percentile(token_lengths, 95)),
        "fold_vocab_sizes": fold_vocab_sizes,
        "fold_max_lengths": fold_max_lengths,
        "note": "vocab/max_length/embedding_matrix fitted separately in every fold (training portion only), never on the whole dataset",
    }

    # ============================================================
    # 5. COMPARE & SAVE RESULTS
    # ============================================================
    logger.info("\n" + "=" * 60)
    logger.info("FC vs CNN1D COMPARISON (LYRICS)")
    logger.info("=" * 60)

    # Call visualize_comparison (only the baseline exists, so compare_fn is skipped)
    visualize_comparison(all_results, model_names, compare_fn=None)

    # Save the result JSON in the same directory as the plots, including dataset_stats
    serialize_and_save_results(
        all_results=all_results,
        approach_name="E6",
        timestamp=timestamp,
        extra_data={"dataset_stats": dataset_stats, "config": get_config_snapshot("E6", n_folds=n_folds, n_repeats=n_repeats)},
        results_dir=run_dir,
    )

    # Close the log file
    teardown_approach_logging(log_handler)

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E6: Lyrics MER")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=AUDIO_DIR,
        help="Audio directory (layout: data_dir/cluster_N/*.mp3)",
    )
    parser.add_argument(
        "--lyrics_dir",
        type=str,
        default=LYRICS_DIR,
        help="Directory with the lyrics (.txt files)"
    )
    parser.add_argument(
        "--glove_path",
        type=str,
        default=GLOVE_PATH,
        help="Path of glove.6B.100d.txt",
    )
    add_cv_args(parser)
    args = parser.parse_args()
    run_e06(args.data_dir, args.lyrics_dir, args.glove_path, n_folds=args.n_folds, n_repeats=args.n_repeats)
