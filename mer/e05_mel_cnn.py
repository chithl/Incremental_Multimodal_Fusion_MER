"""
E5 Runner: Mel Spectrogram-based Music Emotion Recognition.
Pipeline: Audio -> Mel Spectrogram -> FC / CNN_2D / VGG16 / MobileNetV2
Evaluation: Stratified 5-Fold CV, 2 conditions (Baseline vs Augmented).

Usage:
    python e05_mel_cnn.py --data_dir /path/to/mirex/audio
"""

import os
import gc
import sys
import argparse
import json
import logging
import time
import numpy as np
from datetime import datetime

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import (
    get_config_snapshot,
    AUDIO_DIR,
    SAMPLE_RATE,
    MEL_N_MELS,
    MEL_MULTISCALE_N_FFTS,
    NUM_CLASSES,
    N_FOLDS,
    RANDOM_SEED,
    BATCH_SIZE,
    EPOCHS,
    RESULTS_DIR,
    CHECKPOINT_DIR,
)
from utils.data_loader import (
    load_audio_dataset,
    setup_approach_logging,
    teardown_approach_logging,
)
from utils.result_utils import (
    aggregate_fold_results,
    build_result_entry,
    serialize_and_save_results, save_partial_results,
    visualize_after_training,
    visualize_comparison,
)
from preprocessing.audio_preprocessing import (
    preprocess_single_audio,
    filter_dataset_by_quality,
)
from preprocessing.augmentation import augment_new_only
from feature_extraction.mel_spectrogram import (
    extract_mel_spectrogram,
    extract_mel_batch,
    extract_mel_multiscale_batch,
    normalize_mel_batch,
    prepare_for_fc,
    prepare_for_cnn2d,
    prepare_for_transfer,
)
from models.fc_model import build_fc_model
from models.cnn2d_model import build_cnn2d_model, build_transfer_model
from training.trainer import get_callbacks, compute_balanced_class_weights
from evaluation.metrics import compute_all_metrics, compare_conditions
from sklearn.metrics import classification_report
from evaluation.visualization import set_run_dir
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, inner_val_split
from utils.fold_cache import FoldCache

logger = logging.getLogger(__name__)


def run_e05(audio_dir, multiscale: bool = False, approach_name: str = "E5",
                  n_folds=N_FOLDS, n_repeats=1,
                  fold_cache_dir=None, fold_cache_read=None, max_hours=None):
    """
    Mel spectrogram → FC / CNN2D / VGG16 / MobileNetV2.

    E5 trains up to 4 models × 2 conditions × n_total_folds Keras runs. With
    n_repeats=5 this is 200 runs (~9 hours), beyond the budget of one session, and
    it was in fact interrupted twice. The three parameters below split it over several sessions:

      fold_cache_dir  : where the per-fold results are WRITTEN (default CHECKPOINT_DIR/<approach>)
      fold_cache_read : READ-ONLY directory with the cache of an earlier session (Kaggle dataset,
                        because /kaggle/working is cleared between two runs)
      max_hours       : stop deliberately instead of letting the session be cut in the middle of a fold
    """
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from sklearn.model_selection import StratifiedKFold
    from collections import Counter

    n_scales = len(MEL_MULTISCALE_N_FFTS) if multiscale else 1

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"{approach_name}_{timestamp}")
    set_run_dir(run_dir)

    log_handler = setup_approach_logging(approach_name, run_dir)

    logger.info("=" * 60)
    mode = f"MULTI-SCALE ({MEL_MULTISCALE_N_FFTS})" if multiscale else "SINGLE-SCALE"
    logger.info(f"E5: MEL SPECTROGRAM [{mode}]")
    logger.info("=" * 60)

    file_paths, labels = load_audio_dataset(audio_dir)
    file_paths, labels, _ = filter_dataset_by_quality(file_paths, labels)

    X_audio, y_labels = [], []
    for i, (fp, label) in enumerate(zip(file_paths, labels)):
        y = preprocess_single_audio(fp)
        if y is not None:
            X_audio.append(y)
            y_labels.append(label)
        if (i + 1) % 100 == 0:
            logger.info(f"Processed {i+1}/{len(file_paths)}")

    X_audio = np.array(X_audio)
    y_labels = np.array(y_labels)
    if y_labels.min() == 1:
        y_labels -= 1
    logger.info(f"Audio: {X_audio.shape}")

    dataset_stats = {
        "total_samples": len(y_labels),
        "class_distribution": {
            str(k): v for k, v in dict(sorted(Counter(y_labels).items())).items()
        },
    }

    sample_mel = extract_mel_spectrogram(X_audio[0], SAMPLE_RATE)
    mel_time_frames = sample_mel.shape[1]
    logger.info(f"Mel shape per sample: ({MEL_N_MELS}, {mel_time_frames})")

    # FC input dimension depends on the number of scales: 256 (single) or 256*3 (multi)
    fc_input_dim = MEL_N_MELS * 2 * n_scales
    # CNN2D input channels: 1 (single) or n_scales (multi)
    cnn2d_channels = n_scales
    cnn2d_input_shape = (MEL_N_MELS, mel_time_frames, cnn2d_channels)

    # ── Model list ───────────────────────────────────────────
    # Cost measured at n_repeats=5 (25 folds × 2 conditions per model):
    #   FC_MelSpec         21 min    (0.28 / 0.56 min/fold)
    #   CNN2D_MelSpec      4h42'     (4.89 / 6.42 min/fold)  ← the heaviest
    #   VGG16_MelSpec      2h57'     (3.32 / 3.77 min/fold)
    #   MobileNetV2        ~1h       (1.18 min/fold)
    #   → total ≈ 9h at n_repeats=5: does NOT fit one session, needs FoldCache
    #     or n_repeats=1 (≈ 1h50').
    model_configs = {
        "FC_MelSpec": {
            "builder": lambda: build_fc_model(input_dim=fc_input_dim),
            "prepare_fn": prepare_for_fc,
            "needs_transfer": False,
        },
        "CNN2D_MelSpec": {
            "builder": lambda: build_cnn2d_model(
                input_shape=cnn2d_input_shape
            ),
            "prepare_fn": prepare_for_cnn2d,
            "needs_transfer": False,
        },
        "VGG16_MelSpec": {
            "builder": lambda: build_transfer_model("VGG16", (224, 224, 3)),
            # VGG16 preprocess: subtract ImageNet mean, convert RGB→BGR
            "prepare_fn": lambda x: prepare_for_transfer(x, model_name="VGG16"),
            "needs_transfer": True,
        },
        "MobileNetV2_MelSpec": {
            "builder": lambda: build_transfer_model("MobileNetV2", (224, 224, 3)),
            # MobileNetV2 preprocess: scale [0,255]→[-1,1] — DIFFERENT from VGG16!
            "prepare_fn": lambda x: prepare_for_transfer(x, model_name="MobileNetV2"),
            "needs_transfer": True,
        },
    }

    def augment_fn(idx, yt):
        # augment_new_only: returns only the NEW samples and takes the waveforms by index.
        # E5 already has the mel spectrograms of the whole dataset in X_mel_all, so the originals do not
        # need to go through augmentation. See preprocessing/augmentation.py for
        # why this saves ~3.2 GB of peak memory per fold.
        return augment_new_only(
            X_audio, idx, yt, class_aware=True,
            techniques=["noise", "pitch", "stretch"],
        )

    # Pre-extract the mel spectrograms of the whole dataset (once) — avoids extracting 40 times
    logger.info("\nPre-extracting mel spectrograms for the whole dataset...")
    t_pre = time.time()
    if multiscale:
        X_mel_all = extract_mel_multiscale_batch(X_audio, SAMPLE_RATE)
    else:
        X_mel_all = extract_mel_batch(X_audio, SAMPLE_RATE)
    logger.info(f"Pre-extraction done: {X_mel_all.shape} in {(time.time()-t_pre)/60:.1f} min")

    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    all_results = {}

    # Per-fold cache. E5 trains up to 4 models × 2 conditions × n_total_folds
    # Keras runs, so one interruption in the middle loses many hours. A separate cache
    # for each model-condition pair; a re-run skips the folds that already have a result.
    _cache_root = fold_cache_dir or os.path.join(CHECKPOINT_DIR, approach_name)
    _cache_sig = {
        "approach": approach_name,
        "n_folds": n_folds,
        "n_repeats": n_repeats,
        "seed": RANDOM_SEED,
        "n_samples": int(len(y_labels)),
        "multiscale": bool(multiscale),
    }
    logger.info(f"Fold cache: {_cache_root}")
    if fold_cache_read:
        logger.info(f"  also reading from: {fold_cache_read}")
    if max_hours:
        logger.info(f"Time limit: {max_hours}h — stops deliberately before the session ends")

    t_run = time.time()
    stopped_early = False
    fold_minutes = []

    for model_name, config in model_configs.items():
        if stopped_early:
            break
        for condition in ["baseline", "augmented"]:
            if stopped_early:
                break
            logger.info(
                f"\n{'='*60}\nMODEL: {model_name} | CONDITION: {condition}\n{'='*60}"
            )

            cache = FoldCache(
                cache_dir=_cache_root, tag=f"{model_name}_{condition}",
                signature=_cache_sig, read_dirs=fold_cache_read,
            )
            n_done = len(cache.done_folds(n_total_folds))
            if n_done:
                logger.info(f"  {n_done}/{n_total_folds} folds already in the cache")

            fold_results = []
            all_y_true = []
            all_y_pred = []
            all_histories = []
            t_start = time.time()

            for fold, (train_idx, val_idx) in enumerate(skf.split(X_audio, y_labels)):
                # ── Reload if this fold was run in an earlier session ──
                hit = cache.load(fold)
                if hit:
                    fold_results.append(hit["metrics"])
                    all_y_true.extend(hit["y_true"])
                    all_y_pred.extend(hit["y_pred"])
                    all_histories.append(hit["history"])
                    logger.info(f"--- Fold {fold+1}/{n_total_folds}: skipped (already done) "
                                f"Acc={hit['metrics']['accuracy']:.4f}")
                    continue

                # ── Stop deliberately if there is not enough time for another fold ──
                if max_hours:
                    elapsed_h = (time.time() - t_run) / 3600
                    need_h = (np.mean(fold_minutes) / 60) if fold_minutes else 0.0
                    if elapsed_h + need_h > max_hours:
                        logger.warning(
                            f"\nDELIBERATE STOP before {model_name}/{condition} fold {fold+1}: "
                            f"ran {elapsed_h:.2f}h, the next fold needs ~{need_h:.2f}h, "
                            f"beyond {max_hours}h. The results are saved in the cache; run again to continue."
                        )
                        stopped_early = True
                        break

                logger.info(f"\n--- Fold {fold+1}/{n_total_folds} ---")
                t_fold = time.time()
                # Only the LABELS are taken here. The waveforms (X_audio[...]) are a very heavy copy
                # (685 clips ≈ 1.58 GB, 172 clips ≈ 0.40 GB) that numpy fancy indexing
                # always allocates anew. Previously X_va was allocated in every fold
                # but NEVER used (only X_va_mel and y_va are used), and
                # X_tr is needed only by the augmented branch. Allocating only where
                # it is needed lowers the peak memory by ~0.4 GB per augmented fold and
                # ~2.0 GB per baseline fold.
                # seed per fold + validation split INSIDE the training portion
                set_global_seed(RANDOM_SEED + fold)
                fit_idx, iv_idx = inner_val_split(train_idx, y_labels, fold)
                y_tr, y_va = y_labels[fit_idx], y_labels[val_idx]
                y_iv = y_labels[iv_idx]

                # Slice the pre-extracted mel spectrograms, extract only the augmented samples
                # .copy() for val too: the in-place multiscale normalization would modify X_mel_all through a view
                X_tr_mel = X_mel_all[fit_idx].copy()
                X_va_mel = X_mel_all[val_idx].copy()
                X_iv_mel = X_mel_all[iv_idx].copy()

                if condition == "augmented":
                    # Only the waveforms of the ~100 augmented samples exist here,
                    # instead of a copy of 685 clips (1.58 GB) plus an output array of 793
                    # clips (1.82 GB) as before.
                    X_wav_new, y_new = augment_fn(fit_idx, y_tr)
                    if len(X_wav_new) > 0:
                        if multiscale:
                            X_mel_new = extract_mel_multiscale_batch(X_wav_new, SAMPLE_RATE)
                        else:
                            X_mel_new = extract_mel_batch(X_wav_new, SAMPLE_RATE)
                        # Order kept: [originals..., augmented...] in both mel and labels
                        X_tr_mel = np.concatenate([X_tr_mel, X_mel_new], axis=0)
                        y_tr = np.concatenate([y_tr, y_new])
                        del X_mel_new
                    del X_wav_new, y_new
                    gc.collect()

                if multiscale:
                    for c in range(X_tr_mel.shape[-1]):
                        g_mean = X_tr_mel[..., c].mean()
                        g_std = X_tr_mel[..., c].std() or 1.0
                        X_tr_mel[..., c] = (X_tr_mel[..., c] - g_mean) / g_std
                        X_va_mel[..., c] = (X_va_mel[..., c] - g_mean) / g_std
                        X_iv_mel[..., c] = (X_iv_mel[..., c] - g_mean) / g_std
                else:
                    X_tr_mel, X_va_mel, g_mean, g_std = normalize_mel_batch(X_tr_mel, X_va_mel)
                    X_iv_mel = (X_iv_mel - g_mean) / g_std

                logger.info(f"Preparing input for {model_name}...")
                X_tr_in = config["prepare_fn"](X_tr_mel)
                X_va_in = config["prepare_fn"](X_va_mel)
                X_iv_in = config["prepare_fn"](X_iv_mel)

                model = config["builder"]()
                cw = None
                if condition == "baseline":
                    cw = compute_balanced_class_weights(y_tr)

                y_tr_cat = to_categorical(y_tr, NUM_CLASSES)
                y_iv_cat = to_categorical(y_iv, NUM_CLASSES)
                cbs = get_callbacks(
                    fold, f"{model_name}_{condition}",
                    early_stopping_patience=20,
                )
                bs = 16 if config["needs_transfer"] else BATCH_SIZE

                history = model.fit(
                    X_tr_in,
                    y_tr_cat,
                    validation_data=(X_iv_in, y_iv_cat),   # inner validation set
                    batch_size=bs,
                    epochs=EPOCHS,
                    callbacks=cbs,
                    class_weight=cw,
                    verbose=0,
                )
                logger.info(f"Trained {len(history.epoch)} epochs")
                all_histories.append(history.history)

                y_pred = np.argmax(model.predict(X_va_in, verbose=0), axis=1)
                all_y_true.extend(y_va.tolist())
                all_y_pred.extend(y_pred.tolist())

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
                logger.info(
                    f"Fold {fold+1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f} "
                    f"({fold_minutes[-1]:.1f} min)"
                )

                # Save immediately — an interruption loses only the fold in progress
                cache.save(fold, metrics=fm, y_true=y_va, y_pred=y_pred,
                           history=history.history)

                del model
                tf.keras.backend.clear_session()

            if not fold_results:
                logger.warning(f"  {model_name}/{condition}: no fold yet — skipped")
                continue

            training_time_seconds = time.time() - t_start
            rk = f"{model_name}_{condition}"
            mean_metrics = aggregate_fold_results(fold_results)

            all_results[rk] = build_result_entry(
                model_name,
                condition,
                fold_results,
                mean_metrics,
                all_y_true,
                all_y_pred,
                all_histories,
                training_time_seconds,
            )
            save_partial_results(all_results, approach_name, timestamp, results_dir=run_dir)

            logger.info(
                f"\n{rk}: Acc={mean_metrics['accuracy_mean']:.4f}±{mean_metrics['accuracy_std']:.4f}, F1w={mean_metrics['f1_weighted_mean']:.4f}±{mean_metrics['f1_weighted_std']:.4f}"
            )
            visualize_after_training(all_histories, all_y_true, all_y_pred, rk)

    logger.info("\n" + "=" * 60 + "\nE5 RESULT COMPARISON\n" + "=" * 60)

    if not all_results:
        logger.error("No model-condition completed — no result written.")
        teardown_approach_logging(log_handler)
        return {}

    n_expected = len(model_configs) * 2
    complete = (len(all_results) == n_expected
                and all(len(r["fold_results"]) == n_total_folds for r in all_results.values()))
    if not complete:
        logger.warning(
            f"INCOMPLETE RESULTS: {len(all_results)}/{n_expected} model-conditions.\n"
            f"  Save Version, upload {_cache_root} as a dataset, then run again with\n"
            f"  --fold_cache_read <dataset_path> to continue."
        )
    dataset_stats["n_folds"] = n_folds
    dataset_stats["n_repeats"] = n_repeats
    dataset_stats["n_total_folds"] = n_total_folds
    dataset_stats["model_conditions_done"] = len(all_results)
    dataset_stats["model_conditions_expected"] = n_expected
    dataset_stats["is_complete"] = complete
    dataset_stats["stopped_early"] = stopped_early
    dataset_stats["fold_cache_dir"] = _cache_root

    visualize_comparison(
        all_results, sorted({r["model_name"] for r in all_results.values()}),
        compare_fn=compare_conditions,
    )

    serialize_and_save_results(
        all_results=all_results,
        approach_name=approach_name,
        timestamp=timestamp,
        extra_data={"dataset_stats": dataset_stats,
                    "config": get_config_snapshot(approach_name, n_folds=n_folds, n_repeats=n_repeats)},
        results_dir=run_dir,
    )

    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E5: Mel Spectrogram MER",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
At n_repeats=5, E5 trains 4 models × 2 conditions × 25 folds = 200 runs (~9 hours).
Split over several sessions with the fold cache:

  # Session 1
  python e05_mel_cnn.py --n_repeats 5 --max_hours 7
  # Session 2 — continue from the cache uploaded as a dataset
  python e05_mel_cnn.py --n_repeats 5 --max_hours 7 \\
      --fold_cache_read /kaggle/input/e05-fold-cache
        """,
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=AUDIO_DIR,
        help="Directory with the audio files (audio/*.mp3)",
    )
    parser.add_argument("--fold_cache_dir", default=None,
                        help="where the per-fold cache is written (default CHECKPOINT_DIR/<approach>)")
    parser.add_argument("--fold_cache_read", nargs="*", default=None,
                        help="read-only directory with the cache of an earlier session")
    parser.add_argument("--max_hours", type=float, default=None,
                        help="stop deliberately after this many hours, instead of being cut in the middle of a fold")
    add_cv_args(parser)
    args = parser.parse_args()
    run_e05(
        args.data_dir, n_folds=args.n_folds, n_repeats=args.n_repeats,
        fold_cache_dir=args.fold_cache_dir, fold_cache_read=args.fold_cache_read,
        max_hours=args.max_hours,
    )