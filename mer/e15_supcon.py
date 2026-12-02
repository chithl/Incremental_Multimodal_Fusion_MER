"""
E15 Runner: Supervised Contrastive Learning (SupCon).
Two-stage training of a CNN encoder on Mel spectrograms.

Stage 1 — Pre-training (SUPCON_PRETRAIN_EPOCHS epochs):
  Mel Spec → CNN2D encoder → projection head → SupCon loss
  Augmented pairs are generated on the fly by audio augmentation.

Stage 2 — Fine-tuning (SUPCON_FINETUNE_EPOCHS epochs):
  Frozen encoder → Dense(5, softmax) → Categorical CE loss

Ref: Khosla et al. (2020) "Supervised Contrastive Learning." NeurIPS.

Usage:
    python e15_supcon.py --data_dir /path/to/mirex/audio
"""

import os
import sys
import argparse
import numpy as np
import logging
import time
from datetime import datetime

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import (
    get_config_snapshot,
    AUDIO_DIR, SAMPLE_RATE,
    MEL_N_MELS, NUM_CLASSES, N_FOLDS, RANDOM_SEED,
    BATCH_SIZE, RESULTS_DIR, CHECKPOINT_DIR,
    SUPCON_TEMP, SUPCON_PRETRAIN_EPOCHS, SUPCON_FINETUNE_EPOCHS, SUPCON_PROJECTION_DIM,
    EARLY_STOPPING_PATIENCE,
)
from utils.data_loader import load_audio_dataset, setup_approach_logging, teardown_approach_logging
from utils.result_utils import (
    aggregate_fold_results, build_result_entry,
    serialize_and_save_results, visualize_after_training, visualize_comparison,
)
from preprocessing.audio_preprocessing import preprocess_single_audio, filter_dataset_by_quality
from preprocessing.augmentation import augment_train_set
from feature_extraction.mel_spectrogram import extract_mel_batch, normalize_mel_batch, prepare_for_cnn2d
from training.supcon_loss import supervised_contrastive_loss, build_encoder_cnn2d, build_projection_head
from training.trainer import compute_balanced_class_weights
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from utils.fold_cache import FoldCache
from sklearn.metrics import classification_report
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, inner_val_split

logger = logging.getLogger(__name__)


def _pretrain_supcon(encoder, proj_head, X_tr_mel, y_tr, temperature, epochs, batch_size):
    """
    Stage 1: pre-train the encoder + projection head with the SupCon loss.
    Builds one augmented view per sample by using both the original and the augmented copy.
    """
    import tensorflow as tf

    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    n = len(X_tr_mel)
    best_loss = float("inf")
    patience_count = 0
    patience = EARLY_STOPPING_PATIENCE

    for epoch in range(epochs):
        # Shuffle
        idx = np.random.permutation(n)
        epoch_loss = []

        for start in range(0, n, batch_size):
            batch_idx = idx[start:start + batch_size]
            # 2 views: original + horizontal flip along the time axis (cheap augmentation)
            view1 = X_tr_mel[batch_idx]
            # SpecAugment-style: Gaussian noise + random frequency masking
            noise = tf.random.normal(tf.shape(view1), stddev=0.05)
            view2 = view1 + noise
            labels_batch = tf.constant(y_tr[batch_idx], dtype=tf.int32)

            with tf.GradientTape() as tape:
                # Concatenate 2 views → double batch
                combined = tf.concat([view1, view2], axis=0)
                labels_combined = tf.concat([labels_batch, labels_batch], axis=0)

                feats = encoder(combined, training=True)
                projs = proj_head(feats, training=True)
                loss = supervised_contrastive_loss(labels_combined, projs, temperature)

            vars_trainable = encoder.trainable_variables + proj_head.trainable_variables
            grads = tape.gradient(loss, vars_trainable)
            optimizer.apply_gradients(zip(grads, vars_trainable))
            epoch_loss.append(float(loss))

        mean_loss = np.mean(epoch_loss)
        if (epoch + 1) % 20 == 0:
            logger.info(f"  SupCon epoch {epoch + 1}/{epochs}: loss={mean_loss:.4f}")

        # Early stopping
        if mean_loss < best_loss - 1e-4:
            best_loss = mean_loss
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                logger.info(f"  Early stopping at epoch {epoch + 1}")
                break


def _finetune_linear(encoder, X_tr_mel, y_tr, X_va_mel, y_va, epochs, batch_size, class_weights,
                     X_te_mel=None):
    """
    Stage 2: fine-tune a linear head on the frozen encoder.

    (X_va_mel, y_va) is the INNER VALIDATION split of the training portion (early stopping);
    X_te_mel is the test fold, predicted only once.
    """
    import tensorflow as tf
    from tensorflow.keras import layers, Model, Input
    from tensorflow.keras.utils import to_categorical

    # feature_dim from the output shape of the encoder
    dummy = encoder(X_tr_mel[:1], training=False)
    feature_dim = dummy.shape[-1]

    # Build linear classifier
    inp = Input(shape=(feature_dim,))
    out = layers.Dense(NUM_CLASSES, activation="softmax")(inp)
    head = Model(inp, out, name="linear_head")
    head.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Pre-extract features (frozen encoder) — in batches to avoid OOM
    def _encode_batched(X, bs=64):
        parts = []
        for s in range(0, len(X), bs):
            parts.append(encoder(X[s:s+bs], training=False).numpy())
        return np.concatenate(parts, axis=0)

    X_tr_feat = _encode_batched(X_tr_mel)
    X_va_feat = _encode_batched(X_va_mel)

    y_tr_cat = to_categorical(y_tr, NUM_CLASSES)
    y_va_cat = to_categorical(y_va, NUM_CLASSES)

    cbs = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True, verbose=0,
        )
    ]

    head.fit(
        X_tr_feat, y_tr_cat,
        validation_data=(X_va_feat, y_va_cat),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=cbs,
        class_weight=class_weights,
        verbose=0,
    )

    X_out = X_va_feat if X_te_mel is None else _encode_batched(X_te_mel)
    probs = head.predict(X_out, verbose=0)
    return np.argmax(probs, axis=1), head.history.history


def run_e15(audio_dir: str, n_folds=N_FOLDS, n_repeats=1,
                  fold_cache_dir=None, fold_cache_read=None, max_hours=None):
    """
    Two-stage SupCon.

    E15 takes ~49 min/fold, so 25 folds = ~20 hours — beyond any session limit of
    Kaggle. The two parameters below split it over several sessions:

      fold_cache_dir  : where the per-fold results are WRITTEN (default CHECKPOINT_DIR/E15).
                        Folds already present are reloaded and skipped in the next run.
      fold_cache_read : list of READ-ONLY directories with the caches of earlier
                        sessions — on Kaggle, datasets in /kaggle/input, because
                        /kaggle/working is cleared between two runs.
      max_hours       : stop deliberately after this many hours, instead of letting the session be
                        cut in the middle of a fold. A fold is not started if
                        the remaining time is not enough.
    """
    import tensorflow as tf
    from sklearn.model_selection import StratifiedKFold
    from collections import Counter

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"E15_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E15", run_dir)

    logger.info("=" * 60)
    logger.info("E15: SUPERVISED CONTRASTIVE LEARNING (SupCon)")
    logger.info(f"Stage 1: {SUPCON_PRETRAIN_EPOCHS} epochs, τ={SUPCON_TEMP}")
    logger.info(f"Stage 2: {SUPCON_FINETUNE_EPOCHS} epochs (linear fine-tuning)")
    logger.info("=" * 60)

    # ── 1. Load & preprocess ──────────────────────────────────
    file_paths, labels = load_audio_dataset(audio_dir)
    file_paths, labels, _ = filter_dataset_by_quality(file_paths, labels)

    X_audio, y_labels = [], []
    for i, (fp, label) in enumerate(zip(file_paths, labels)):
        y = preprocess_single_audio(fp)
        if y is not None:
            X_audio.append(y)
            y_labels.append(label)
        if (i + 1) % 100 == 0:
            logger.info(f"Processed {i + 1}/{len(file_paths)}")

    X_audio = np.array(X_audio)
    y_labels = np.array(y_labels)
    if y_labels.min() == 1:
        y_labels -= 1

    dataset_stats = {
        "total_samples": len(y_labels),
        "class_distribution": {str(k): v for k, v in dict(sorted(Counter(y_labels).items())).items()},
    }

    # Pre-extract the mel spectrograms of the whole dataset (once, avoids extracting 5 times)
    logger.info("\nPre-extracting mel spectrograms...")
    X_mel_all = extract_mel_batch(X_audio, SAMPLE_RATE)
    X_mel_all = prepare_for_cnn2d(X_mel_all).astype(np.float32)
    mel_time_frames = X_mel_all.shape[2]
    mel_input_shape = (MEL_N_MELS, mel_time_frames, 1)
    logger.info(f"Mel shape: {X_mel_all.shape}, input shape: {mel_input_shape}")

    # ── 2. CV Loop ────────────────────────────────────────────
    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    fold_results = []
    all_y_true, all_y_pred, all_histories = [], [], []
    t_start = time.time()

    cache = FoldCache(
        cache_dir=fold_cache_dir or os.path.join(CHECKPOINT_DIR, "E15"),
        tag="supcon",
        signature={
            "approach": "E15",
            "n_folds": n_folds,
            "n_repeats": n_repeats,
            "seed": RANDOM_SEED,
            "n_samples": int(len(y_labels)),
            "pretrain_epochs": SUPCON_PRETRAIN_EPOCHS,
        },
        read_dirs=fold_cache_read,
    )
    n_done = len(cache.done_folds(n_total_folds))
    logger.info(f"Fold cache: {cache.cache_dir} | {n_done}/{n_total_folds} folds already present")
    if cache.read_dirs:
        logger.info(f"  also reading from: {cache.read_dirs}")
    if max_hours:
        logger.info(f"Time limit: {max_hours}h — will stop deliberately before the session ends")

    stopped_early = False
    fold_minutes = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_audio, y_labels)):
        y_tr = y_labels[train_idx]
        y_va = y_labels[val_idx]

        # ── Load from the cache if this fold was run in an earlier session ──
        hit = cache.load(fold)
        if hit:
            fold_results.append(hit["metrics"])
            all_y_true.extend(hit["y_true"])
            all_y_pred.extend(hit["y_pred"])
            all_histories.append(hit["history"])
            logger.info(f"--- Fold {fold + 1}/{n_total_folds}: skipped (result already present) "
                        f"Acc={hit['metrics']['accuracy']:.4f}")
            continue

        # ── Stop deliberately if there is not enough time for another fold ──
        if max_hours:
            elapsed_h = (time.time() - t_start) / 3600
            need_h = (np.mean(fold_minutes) / 60) if fold_minutes else 0.0
            if elapsed_h + need_h > max_hours:
                logger.warning(
                    f"\nDELIBERATE STOP before fold {fold + 1}: ran {elapsed_h:.2f}h, "
                    f"the next fold needs ~{need_h:.2f}h, beyond the limit of {max_hours}h.\n"
                    f"Results of {len(fold_results)}/{n_total_folds} folds are saved in the cache — "
                    f"run again to continue."
                )
                stopped_early = True
                break

        logger.info(f"\n--- Fold {fold + 1}/{n_total_folds} ---")
        t_fold = time.time()

        # seed per fold (deterministic SupCon loop) + validation split INSIDE the training portion.
        # SupCon and the linear head are trained on fit_idx; early stopping of the linear head
        # on iv_idx; the test fold val_idx is used only for scoring.
        set_global_seed(RANDOM_SEED + fold)
        fit_idx, iv_idx = inner_val_split(train_idx, y_labels, fold)
        y_tr = y_labels[fit_idx]
        y_iv = y_labels[iv_idx]

        # Normalize mel per fold (fit on the fitted part, apply to the inner validation split + test fold)
        X_tr_mel_raw = X_mel_all[fit_idx, :, :, 0]
        X_va_mel_raw = X_mel_all[val_idx, :, :, 0]
        X_tr_mel_raw, X_va_mel_raw, g_mean, g_std = normalize_mel_batch(X_tr_mel_raw, X_va_mel_raw)
        X_iv_mel_raw = (X_mel_all[iv_idx, :, :, 0] - g_mean) / g_std
        X_tr_mel = prepare_for_cnn2d(X_tr_mel_raw).astype(np.float32)
        X_va_mel = prepare_for_cnn2d(X_va_mel_raw).astype(np.float32)
        X_iv_mel = prepare_for_cnn2d(X_iv_mel_raw).astype(np.float32)

        # Build fresh encoder + projection head per fold
        encoder = build_encoder_cnn2d(mel_input_shape, feature_dim=256)
        proj_head = build_projection_head(feature_dim=256, projection_dim=SUPCON_PROJECTION_DIM)

        # Stage 1: SupCon pre-training
        logger.info(f"Stage 1: SupCon pre-training ({SUPCON_PRETRAIN_EPOCHS} epochs)...")
        _pretrain_supcon(
            encoder, proj_head,
            X_tr_mel, y_tr,
            temperature=SUPCON_TEMP,
            epochs=SUPCON_PRETRAIN_EPOCHS,
            batch_size=BATCH_SIZE,
        )

        # Stage 2: Linear fine-tuning (encoder frozen)
        logger.info(f"Stage 2: Linear fine-tuning ({SUPCON_FINETUNE_EPOCHS} epochs)...")
        class_weights = compute_balanced_class_weights(y_tr)
        y_pred, history = _finetune_linear(
            encoder, X_tr_mel, y_tr, X_iv_mel, y_iv,
            epochs=SUPCON_FINETUNE_EPOCHS,
            batch_size=BATCH_SIZE,
            class_weights=class_weights,
            X_te_mel=X_va_mel,
        )

        all_y_true.extend(y_va.tolist())
        all_y_pred.extend(y_pred.tolist())
        all_histories.append(history)

        fm = compute_all_metrics(y_va, y_pred)
        report_dict = classification_report(
            y_va, y_pred, output_dict=True,
            labels=[0, 1, 2, 3, 4],
            target_names=["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"],
            zero_division=0,
        )
        fm["f1_per_class"] = {
            "Dynamic":  report_dict["Dynamic"]["f1-score"],
            "Happy":    report_dict["Happy"]["f1-score"],
            "Sad":      report_dict["Sad"]["f1-score"],
            "Relaxing": report_dict["Relaxing"]["f1-score"],
            "Anxious":  report_dict["Anxious"]["f1-score"],
        }
        fold_results.append(fm)
        fold_minutes.append((time.time() - t_fold) / 60)
        logger.info(f"Fold {fold + 1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f} "
                    f"({fold_minutes[-1]:.1f} min)")

        # Save immediately — this fold is not lost even if the session is cut
        cache.save(fold, metrics=fm, y_true=y_va, y_pred=y_pred, history=history)

        del encoder, proj_head
        tf.keras.backend.clear_session()

    # ── 3. Save ───────────────────────────────────────────────
    if not fold_results:
        logger.error(
            "No fold completed — no result written. "
            "Check whether --max_hours is too small."
        )
        teardown_approach_logging(log_handler)
        return {}

    training_time_seconds = time.time() - t_start
    mean_metrics = aggregate_fold_results(fold_results)
    all_results = {
        "SupCon_baseline": build_result_entry(
            "SupCon_CNN2D", "baseline",
            fold_results, mean_metrics,
            all_y_true, all_y_pred,
            all_histories, training_time_seconds,
        )
    }

    complete = len(fold_results) == n_total_folds
    logger.info(
        f"\nSupCon ({len(fold_results)}/{n_total_folds} fold"
        f"{'' if complete else ' — INCOMPLETE'}): "
        f"Acc={mean_metrics['accuracy_mean']:.4f}±{mean_metrics['accuracy_std']:.4f}, "
        f"F1w={mean_metrics['f1_weighted_mean']:.4f}±{mean_metrics['f1_weighted_std']:.4f}"
    )
    if not complete:
        logger.warning(
            f"INCOMPLETE RESULTS — {n_total_folds - len(fold_results)} folds left.\n"
            f"  Save Version, upload {cache.cache_dir} as a dataset, then run again with\n"
            f"  --fold_cache_read <dataset_path> to continue from the folds already done."
        )
    visualize_after_training(all_histories, all_y_true, all_y_pred, "SupCon_baseline")
    visualize_comparison(all_results, ["SupCon_CNN2D"])

    dataset_stats["folds_completed"] = len(fold_results)
    dataset_stats["folds_expected"] = n_total_folds
    dataset_stats["is_complete"] = complete
    dataset_stats["stopped_early"] = stopped_early
    dataset_stats["fold_cache_dir"] = cache.cache_dir

    serialize_and_save_results(
        all_results=all_results,
        approach_name="E15",
        timestamp=timestamp,
        extra_data={"dataset_stats": dataset_stats, "config": get_config_snapshot("E15", n_folds=n_folds, n_repeats=n_repeats)},
        results_dir=run_dir,
    )

    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E15: SupCon MER",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
E15 takes ~49 min/fold → 25 folds ≈ 20 hours, must be split over several sessions:

  # Session 1 — deliberate stop after 10h
  python e15_supcon.py --n_repeats 5 --max_hours 10

  # Session 2 — continue from the cache of session 1 (uploaded as a dataset)
  python e15_supcon.py --n_repeats 5 --max_hours 10 \\
      --fold_cache_read /kaggle/input/e15-fold-cache
        """,
    )
    parser.add_argument("--data_dir", type=str, default=AUDIO_DIR)
    parser.add_argument("--fold_cache_dir", default=None,
                        help="where the per-fold cache is written (default CHECKPOINT_DIR/E15)")
    parser.add_argument("--fold_cache_read", nargs="*", default=None,
                        help="read-only directory with the cache of an earlier session")
    parser.add_argument("--max_hours", type=float, default=None,
                        help="stop deliberately after this many hours, instead of being cut in the middle of a fold")
    add_cv_args(parser)
    args = parser.parse_args()
    run_e15(
        args.data_dir, n_folds=args.n_folds, n_repeats=args.n_repeats,
        fold_cache_dir=args.fold_cache_dir, fold_cache_read=args.fold_cache_read,
        max_hours=args.max_hours,
    )
