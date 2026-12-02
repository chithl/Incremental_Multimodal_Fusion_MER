"""
E9 Runner: MERT Music Understanding Embeddings.
Pipeline: Audio → MERT-v1-330M (frozen) → 1024-d embedding → FC / MLP

Pre-extracts the embeddings of the whole dataset once (no re-extraction per fold).
Trains SVM / LR and FC classifiers under repeated stratified cross-validation.
Augmentation: augmented waveforms → MERT embeddings → expanded training set.

Ref: Li et al. (2023) "MERT: Acoustic Music Understanding Model
     with Large-Scale Self-supervised Training." ICLR 2024.
     https://huggingface.co/m-a-p/MERT-v1-330M

Usage:
    python e09_mert.py --data_dir /path/to/mirex/audio
"""

import copy  # Clones the sklearn model for each fold, so no state leaks.
import os  # Paths and directories.
import sys  # Adds the internal module path to PYTHONPATH.
import argparse  # Command-line arguments.
import numpy as np  # Array computations.
import logging  # Logging throughout the run.
import time  # Timing of extraction / training.
from datetime import datetime  # Timestamp for the result directory.
from collections import Counter  # Class distribution counts.

# Reduces TensorFlow log noise (hides low-level INFO/WARNING of the C++ backend).
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# Makes the internal modules importable when the script is run directly.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from configs.config import (
    get_config_snapshot,
    AUDIO_DIR, SAMPLE_RATE,
    NUM_CLASSES, N_FOLDS, RANDOM_SEED,
    BATCH_SIZE, EARLY_STOPPING_PATIENCE, REDUCE_LR_PATIENCE,
    REDUCE_LR_FACTOR, REDUCE_LR_MIN, RESULTS_DIR,
    MERT_EMBEDDING_DIM, MERT_LAYER,
    MERT_LEARNING_RATE, MERT_EPOCHS, MERT_BATCH_SIZE,
)
from utils.data_loader import load_audio_dataset, setup_approach_logging, teardown_approach_logging
from utils.result_utils import (
    aggregate_fold_results, build_result_entry,
    serialize_and_save_results, save_partial_results, visualize_after_training, visualize_comparison,
)
from preprocessing.audio_preprocessing import preprocess_single_audio, filter_dataset_by_quality
from preprocessing.augmentation import augment_train_set
from feature_extraction.mert_extractor import extract_mert_batch, release_mert
from training.trainer import compute_balanced_class_weights
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, inner_val_split

# Module-level logger reporting progress per phase / fold / model.
logger = logging.getLogger(__name__)


def _build_fc_mert(input_dim: int, num_classes: int = NUM_CLASSES, lr: float = MERT_LEARNING_RATE):
    """
    FC classifier on frozen 1024-d MERT embeddings.
    Small dataset (548 training samples) → strong regularization: input dropout + L2 + high dropout.
    No BN (noisy with batch_size=32 on 548 samples).
    """
    import tensorflow as tf  # Local import to avoid the overhead when FC is not used.
    from tensorflow.keras import layers, Model, Input, regularizers  # Layers of the classification head.

    inp = Input(shape=(input_dim,))  # MERT embedding vector of each sample.
    # Input dropout: regularizes the 1024-d embeddings before the head
    x = layers.Dropout(0.3)(inp)  # Input dropout against overfitting.
    x = layers.Dense(
        256, activation="relu",  # Non-linear hidden layer.
        kernel_regularizer=regularizers.l2(1e-3),  # L2 penalty on large weights.
    )(x)
    x = layers.Dropout(0.5)(x)  # Strong dropout before the output layer.
    out = layers.Dense(num_classes, activation="softmax")(x)  # Probabilities of the 5 emotion clusters.

    model = Model(inp, out, name="FC_MERT")  # Builds the Keras model graph.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),  # Adam with the configured learning rate.
        loss="categorical_crossentropy",  # Loss for one-hot multi-class labels.
        metrics=["accuracy"],  # Accuracy tracked during training / validation.
    )
    return model


def run_e09(
    audio_dir: str = AUDIO_DIR,
    svm_c: float = 5.0,
    lr_c: float = 1.0,
    mert_layer=None,
    experiment_tag: str = "",
    n_folds=N_FOLDS,
    n_repeats=1,
):
    """
    Runs E9: frozen MERT embeddings → LR / SVM / FC classifier.

    Args:
        svm_c:          SVM regularization parameter C (default 5.0)
        lr_c:           LogReg regularization parameter C (default 1.0)
        mert_layer:     MERT layer to extract ('all' or int 0-24; None → value from config)
        experiment_tag: short label appended to the result directory name, e.g. 'svm_c20' or 'layer23'
    """
    import tensorflow as tf  # Callbacks + clear_session for the FC branch.
    from tensorflow.keras.utils import to_categorical  # Integer labels -> one-hot.
    from sklearn.model_selection import StratifiedKFold  # Folds that keep the class distribution.

    # ── Resolve effective parameters ──────────────────────────
    # If the CLI does not give a layer, use the default from config.
    effective_layer = MERT_LAYER if mert_layer is None else mert_layer
    # The CLI passes a string; convert "23" → int if it is a number
    if isinstance(effective_layer, str) and effective_layer.lstrip("-").isdigit():
        effective_layer = int(effective_layer)  # Normalizes the type for the extractor.

    os.makedirs(RESULTS_DIR, exist_ok=True)  # Creates the result root directory if needed.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # Timestamp that identifies the run.
    tag_suffix = f"__{experiment_tag}" if experiment_tag else ""  # Experiment tag.
    run_dir = os.path.join(RESULTS_DIR, f"E9_{timestamp}{tag_suffix}")  # Directory of the current run.
    set_run_dir(run_dir)  # Shares run_dir with the visualization module.
    log_handler = setup_approach_logging("E9", run_dir)  # Ghi log ra file + console.

    logger.info("=" * 60)
    logger.info("E9: MERT-v1-330M EMBEDDINGS → LR / SVM / FC")
    logger.info(f"Embedding dim: {MERT_EMBEDDING_DIM}, Layer: {effective_layer}")
    logger.info(f"SVM C={svm_c}, LogReg C={lr_c}")
    if experiment_tag:
        logger.info(f"[EXPERIMENT] {experiment_tag}")
        # Note on the settings, to tell versions apart
        _changes = []
        if mert_layer is not None:
            _changes.append(f"mert_layer={effective_layer} (default='all')")
        if abs(svm_c - 5.0) > 1e-6:
            _changes.append(f"svm_c={svm_c} (default=5.0)")
        if abs(lr_c - 1.0) > 1e-6:
            _changes.append(f"lr_c={lr_c} (default=1.0)")
        logger.info(f"[CHANGES vs default] {' | '.join(_changes) or 'none'}")
    logger.info("=" * 60)

    # ── 1. Load & preprocess audio ────────────────────────────
    file_paths, labels = load_audio_dataset(audio_dir)  # File list and original labels.
    file_paths, labels, _ = filter_dataset_by_quality(file_paths, labels)  # Removes unreadable / low-rate / low-RMS files.

    X_audio, y_labels = [], []  # Normalized waveforms and their labels.
    for i, (fp, label) in enumerate(zip(file_paths, labels)):
        y = preprocess_single_audio(fp)  # Load + resample + pad/truncate to the standard length.
        if y is not None:
            X_audio.append(y)
            y_labels.append(label)
        if (i + 1) % 100 == 0:
            logger.info(f"Processed {i + 1}/{len(file_paths)}")

    X_audio = np.array(X_audio, dtype=np.float32)  # Numpy array for batch processing.
    y_labels = np.array(y_labels)  # Integer labels.
    if y_labels.min() == 1:
        y_labels -= 1  # Labels from 1..5 to 0..4.

    dataset_stats = {  # Dataset statistics stored in the result JSON.
        "total_samples": len(y_labels),
        "class_distribution": {
            str(k): v for k, v in dict(sorted(Counter(y_labels).items())).items()
        },
    }
    logger.info(f"Dataset: {len(y_labels)} samples")
    logger.info(f"Class dist: {dataset_stats['class_distribution']}")

    # ── 2. Pre-extract MERT embeddings (once for the whole dataset) ─
    logger.info("\nExtracting MERT embeddings (full dataset)...")
    t_extract = time.time()
    X_emb = extract_mert_batch(  # Embeddings of every clip (inference only, frozen model).
        X_audio, sr=SAMPLE_RATE, layer=effective_layer, batch_size=MERT_BATCH_SIZE
    )
    logger.info(
        f"MERT extraction done: {X_emb.shape} in {(time.time()-t_extract)/60:.1f} min"
    )
    # Releases MERT from the GPU — frees ~2-3 GB of VRAM for Keras training
    release_mert()  # Frees VRAM for the classifier training that follows.

    # ── 3. CV Loop ────────────────────────────────────────────
    # FC: Keras head with strong regularization
    # SVM/LogReg: sklearn — usually better than a NN for frozen embeddings + small data
    keras_configs = {  # Configuration of the Keras heads.
        "FC_MERT": {
            "builder": lambda: _build_fc_mert(X_emb.shape[1]),
        },
    }

    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)  # Shuffled CV with a fixed seed.
    all_results = {}  # Results of every model / condition.

    # ── 3a. Pre-extract the augmented embeddings (once, shared by every model) ──
    # Avoids loading / releasing MERT N_models × N_folds times
    logger.info("\nPre-extracting augmented embeddings (per fold)...")
    aug_cache = {}   # fold_idx → {"full": (X_new, y_new), "fit": (X_new, y_new)}, NEW part only, not scaled
    folds_list = list(skf.split(X_emb, y_labels))  # Splits fixed in advance so that every model uses the same ones.
    inner_cache = {}  # fold_idx -> (fit_idx, iv_idx)

    def _aug_new(base_idx):
        """Augments the clips base_idx and returns (MERT embeddings, labels) of the NEW samples."""
        X_tr_wav_aug, y_tr_aug = augment_train_set(  # Augments only the training portion.
            X_audio[base_idx], y_labels[base_idx],
            class_aware=True,
            techniques=["noise", "pitch", "stretch"],
        )
        n_orig = len(base_idx)  # Number of original samples (first part of the returned array).
        X_wav_new = X_tr_wav_aug[n_orig:]  # Only the newly added augmented waveforms.
        y_new = y_tr_aug[n_orig:]  # Labels of the augmented samples.
        if len(X_wav_new) == 0:
            return np.zeros((0, X_emb.shape[1]), dtype=X_emb.dtype), np.zeros((0,), dtype=y_labels.dtype)
        X_emb_aug = extract_mert_batch(  # Embeddings of the new augmented samples.
            X_wav_new, sr=SAMPLE_RATE,
            layer=effective_layer, batch_size=MERT_BATCH_SIZE,
        )
        return X_emb_aug, y_new

    for fold_idx, (train_idx, val_idx) in enumerate(folds_list):
        # seed per fold (deterministic augmentation) + validation split INSIDE the training portion.
        # Two augmented sets per fold:
        #   "full": from the WHOLE training portion, for SVM/LR (no model selection), the augmentation
        #           control SVM_MERT_augmented;
        #   "fit" : from the FITTED PART, for the FC head - augmented copies of inner validation clips
        #           never enter the fitted part.
        fit_idx, iv_idx = inner_val_split(train_idx, y_labels, fold_idx)
        inner_cache[fold_idx] = (fit_idx, iv_idx)
        set_global_seed(RANDOM_SEED + fold_idx)
        aug_full = _aug_new(train_idx)
        set_global_seed(RANDOM_SEED + fold_idx)
        aug_fit = _aug_new(fit_idx)
        aug_cache[fold_idx] = {"full": aug_full, "fit": aug_fit}  # only the NEW part; originals are taken by index
        logger.info(f"  Fold {fold_idx+1}: {len(aug_full[1])} augmented samples (training portion, SVM/LR) | "
                    f"{len(aug_fit[1])} (fitted part, FC)")
    release_mert()  # Makes sure the MERT extractor is released once the augmentation cache is built.

    # ── Helper: scale per fold ────────────────────────────────
    def _prepare_fold(fold_idx, train_idx, val_idx, condition, inner=False):
        """Returns X_tr, y_tr, X_va, y_va, X_iv, y_iv (StandardScaler fit on train).

        inner=False (SVM/LR): train = the whole training portion of the fold.
        inner=True  (FC):     train = the fitted part; (X_iv, y_iv) = inner validation split for
                              early stopping. val_idx (the test fold) is used only for scoring.
        """
        fit_idx, iv_idx = inner_cache[fold_idx]
        base_idx = fit_idx if inner else train_idx
        X_tr_raw = X_emb[base_idx]
        y_tr = y_labels[base_idx]
        if condition == "augmented":  # add the augmented samples generated from the part used for fitting
            X_new, y_new = aug_cache[fold_idx]["fit" if inner else "full"]
            X_tr_raw = np.concatenate([X_tr_raw, X_new], axis=0)
            y_tr = np.concatenate([y_tr, y_new], axis=0)
        X_va_raw = X_emb[val_idx]  # The test fold always uses non-augmented data.
        y_va = y_labels[val_idx]

        scaler = StandardScaler()  # Scaler fitted on the training portion.
        X_tr = scaler.fit_transform(X_tr_raw)
        X_va = scaler.transform(X_va_raw)
        X_iv = scaler.transform(X_emb[iv_idx]) if inner else None
        y_iv = y_labels[iv_idx] if inner else None
        return X_tr, y_tr, X_va, y_va, X_iv, y_iv

    # ── Sklearn models (LogReg + SVM) ────────────────────────
    sklearn_configs = {  # Configuration of the sklearn models on frozen embeddings.
        "LR_MERT": LogisticRegression(
            C=lr_c, max_iter=1000, solver="lbfgs",
            class_weight="balanced",
            random_state=RANDOM_SEED,
        ),
        "SVM_MERT": SVC(
            kernel="rbf", C=svm_c, gamma="scale",
            class_weight="balanced", probability=False,
            random_state=RANDOM_SEED,
        ),
    }

    for model_name, sk_model in sklearn_configs.items():  # Every sklearn model.
        for condition in ["baseline", "augmented"]:  # Each model runs under 2 training conditions.
            logger.info(f"\n{'='*60}\nMODEL: {model_name} | CONDITION: {condition}\n{'='*60}")
            fold_results = []  # Per-fold metrics.
            all_y_true, all_y_pred = [], []  # True / predicted labels accumulated over the CV.
            t_start = time.time()  # Start timing this model-condition.

            for fold, (train_idx, val_idx) in enumerate(folds_list):
                logger.info(f"\n--- Fold {fold + 1}/{n_total_folds} ---")
                set_global_seed(RANDOM_SEED + fold)
                X_tr, y_tr, X_va, y_va, _, _ = _prepare_fold(fold, train_idx, val_idx, condition)  # Fold data.

                clf = copy.deepcopy(sk_model)  # Fresh model for this fold.
                clf.fit(X_tr, y_tr)  # Fit on the training portion.
                y_pred = clf.predict(X_va)  # Predict on the test fold.

                all_y_true.extend(y_va.tolist())  # Collect true labels.
                all_y_pred.extend(y_pred.tolist())  # Collect predicted labels.

                fm = compute_all_metrics(y_va, y_pred)  # Accuracy / F1 / confusion matrix.
                report_dict = classification_report(
                    y_va, y_pred, output_dict=True,
                    labels=[0, 1, 2, 3, 4],
                    target_names=["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"],
                    zero_division=0,
                )
                fm["f1_per_class"] = {c: report_dict[c]["f1-score"]
                                      for c in ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]}
                fold_results.append(fm)  # Metrics of the current fold.
                logger.info(f"Fold {fold+1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}")

            training_time_seconds = time.time() - t_start  # Total time of the model-condition.
            result_key = f"{model_name}_{condition}"  # Unique key in all_results.
            mean_metrics = aggregate_fold_results(fold_results)  # Mean±std qua folds.
            all_results[result_key] = build_result_entry(  # Standard result structure for saving / plotting.
                model_name, condition,
                fold_results, mean_metrics,
                all_y_true, all_y_pred,
                [],  # no histories for sklearn
                training_time_seconds,
            )
            save_partial_results(all_results, "E9", timestamp, results_dir=run_dir)
            logger.info(
                f"\n{result_key}: Acc={mean_metrics['accuracy_mean']:.4f}"
                f"±{mean_metrics['accuracy_std']:.4f}"
            )
            visualize_after_training([], all_y_true, all_y_pred, result_key)  # Confusion matrix / report of the model-condition.

    # ── Keras FC model ────────────────────────────────────────
    for model_name, config in keras_configs.items():  # Every Keras model.
        for condition in ["baseline", "augmented"]:  # Baseline and augmented, as for sklearn.
            logger.info(f"\n{'='*60}\nMODEL: {model_name} | CONDITION: {condition}\n{'='*60}")

            fold_results = []  # Per-fold metrics.
            all_y_true, all_y_pred, all_histories = [], [], []  # Aggregated data and learning curves.
            t_start = time.time()  # Timing of the FC branch.

            for fold, (train_idx, val_idx) in enumerate(folds_list):
                logger.info(f"\n--- Fold {fold + 1}/{n_total_folds} ---")
                set_global_seed(RANDOM_SEED + fold)
                X_tr, y_tr, X_va, y_va, X_iv, y_iv = _prepare_fold(fold, train_idx, val_idx, condition, inner=True)

                class_weights = compute_balanced_class_weights(y_tr)  # Balances the classes of the fitted data.
                y_tr_cat = to_categorical(y_tr, NUM_CLASSES)  # One-hot train labels.
                y_iv_cat = to_categorical(y_iv, NUM_CLASSES)  # one-hot labels of the inner validation split

                model = config["builder"]()  # New model for every fold.

                callbacks = [  # Early stopping + LR reduction when the validation loss plateaus.
                    tf.keras.callbacks.EarlyStopping(
                        monitor="val_loss",
                        patience=30,           # 10 is too aggressive — the validation loss is noisy on a small split
                        restore_best_weights=True,
                        verbose=0,
                    ),
                    tf.keras.callbacks.ReduceLROnPlateau(
                        monitor="val_loss",
                        factor=REDUCE_LR_FACTOR,
                        patience=REDUCE_LR_PATIENCE,
                        min_lr=REDUCE_LR_MIN,
                        verbose=0,
                    ),
                ]

                history = model.fit(  # Train FC on the scaled embeddings.
                    X_tr, y_tr_cat,
                    validation_data=(X_iv, y_iv_cat),   # inner validation set
                    batch_size=BATCH_SIZE,
                    epochs=MERT_EPOCHS,
                    callbacks=callbacks,
                    class_weight=class_weights,
                    verbose=0,
                )
                logger.info(f"Trained {len(history.epoch)} epochs")
                all_histories.append(history.history)  # Per-epoch loss/acc for the curves.

                y_pred = np.argmax(model.predict(X_va, verbose=0), axis=1)  # Predicted labels from the softmax.
                all_y_true.extend(y_va.tolist())
                all_y_pred.extend(y_pred.tolist())

                fm = compute_all_metrics(y_va, y_pred)  # Metrics of the current fold.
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
                logger.info(
                    f"Fold {fold + 1}: Acc={fm['accuracy']:.4f}, "
                    f"F1w={fm['f1_weighted']:.4f}, F1m={fm['f1_macro']:.4f}"
                )

                del model  # Deletes the model to free RAM/VRAM.
                tf.keras.backend.clear_session()  # Clears the TensorFlow graph between folds.

            training_time_seconds = time.time() - t_start  # Total time of the FC branch for this condition.
            result_key = f"{model_name}_{condition}"  # Result key.
            mean_metrics = aggregate_fold_results(fold_results)  # mean ± std.

            all_results[result_key] = build_result_entry(
                model_name, condition,
                fold_results, mean_metrics,
                all_y_true, all_y_pred,
                all_histories, training_time_seconds,
            )
            save_partial_results(all_results, "E9", timestamp, results_dir=run_dir)

            logger.info(f"\n{'='*60}\nRESULTS {result_key}:")
            logger.info(
                f"  Accuracy: {mean_metrics['accuracy_mean']:.4f} "
                f"± {mean_metrics['accuracy_std']:.4f}"
            )
            logger.info(
                f"  F1 Weighted: {mean_metrics['f1_weighted_mean']:.4f} "
                f"± {mean_metrics['f1_weighted_std']:.4f}"
            )
            logger.info(
                f"  F1 Macro: {mean_metrics['f1_macro_mean']:.4f} "
                f"± {mean_metrics['f1_macro_std']:.4f}"
            )

            visualize_after_training(all_histories, all_y_true, all_y_pred, result_key)  # Curves + confusion matrix + report.

    # ── 4. Baseline vs augmented comparison ─────────────────────
    all_model_names = list(sklearn_configs.keys()) + list(keras_configs.keys())  # Base model names to compare.
    visualize_comparison(all_results, all_model_names)  # Baseline / augmented comparison plot.

    # ── 5. Save results ───────────────────────────────────────
    serialize_and_save_results(  # Saves every result + metadata as JSON.
        all_results=all_results,
        approach_name="E9",
        timestamp=timestamp,
        extra_data={
            "dataset_stats": dataset_stats,
            "mert_embedding_shape": list(X_emb.shape),
            "experiment": {
                "tag": experiment_tag or "default",
                "mert_layer": str(effective_layer),
                "svm_c": svm_c,
                "lr_c": lr_c,
            },
            "config": get_config_snapshot("E9", n_folds=n_folds, n_repeats=n_repeats),
        },
        results_dir=run_dir,
    )

    teardown_approach_logging(log_handler)  # Closes the log handler to avoid duplicate logs in later runs.
    return all_results  # Result dict, so the function can be called from another script.


if __name__ == "__main__":  # Entry point when the file is run from the CLI.
    parser = argparse.ArgumentParser(
        description="E9: MERT frozen embeddings → LR / SVM / FC",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example runs:
  # default (svm_c=5, layer=all)
  python e09_mert.py

  # Experiment 1: larger SVM C → less regularization
  python e09_mert.py --svm_c 20 --experiment_tag svm_c20

  # Experiment 2: a specific layer instead of the mean of all layers
  python e09_mert.py --mert_layer 23 --experiment_tag layer23

  # Both
  python e09_mert.py --svm_c 20 --mert_layer 23 --experiment_tag svm_c20_layer23
        """,
    )
    parser.add_argument("--data_dir", type=str, default=AUDIO_DIR,
                        help="Audio directory (default: config.AUDIO_DIR)")
    parser.add_argument("--svm_c", type=float, default=5.0,
                        help="SVM C parameter (default 5.0)")
    parser.add_argument("--lr_c", type=float, default=1.0,
                        help="LogisticRegression C parameter (default 1.0)")
    parser.add_argument("--mert_layer", type=str, default=None,
                        help="MERT layer: 'all' (mean of 25 layers) or int 0-24, e.g. '23'")
    parser.add_argument("--experiment_tag", type=str, default="",
                        help="Short label appended to the result directory name, e.g. 'svm_c20' or 'layer23'")
    add_cv_args(parser)
    args = parser.parse_args()  # Parses every command-line argument.
    run_e09(  # Calls the main function with the parsed arguments.
        audio_dir=args.data_dir,
        svm_c=args.svm_c,
        lr_c=args.lr_c,
        mert_layer=args.mert_layer,
        experiment_tag=args.experiment_tag,
        n_folds=args.n_folds,
        n_repeats=args.n_repeats,
)
