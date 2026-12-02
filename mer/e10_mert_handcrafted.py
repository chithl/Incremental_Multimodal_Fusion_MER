"""
E10: MERT-1024d + Handcrafted-307d Early Fusion -> SVM / LR / FC

Feature vector (1331-d):
  - MERT-v1-330M frozen, mean of all 25 hidden states -> 1024-d
  - Handcrafted: MFCC(mean+std+delta) + Mel(mean+std) + Chroma + Tonnetz +
                 SpectralContrast + ZCR + RMS + SpCentroid + SpBandwidth + Tempo -> 307-d

Rationale: MERT captures global music semantics; handcrafted captures low-level
acoustic dynamics (tempo, timbre, harmony) that MERT may underweight for MER.
Both parts scaled jointly via StandardScaler before classifier training.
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
    BATCH_SIZE, REDUCE_LR_PATIENCE, REDUCE_LR_FACTOR, REDUCE_LR_MIN,
    RESULTS_DIR,
    MERT_EMBEDDING_DIM, MERT_LAYER,
    MERT_LEARNING_RATE, MERT_EPOCHS, MERT_BATCH_SIZE,
)
from utils.data_loader import load_audio_dataset, setup_approach_logging, teardown_approach_logging
from utils.result_utils import (
    aggregate_fold_results, build_result_entry,
    serialize_and_save_results, save_partial_results, visualize_after_training, visualize_comparison,
)
from preprocessing.audio_preprocessing import preprocess_single_audio, filter_dataset_by_quality
from feature_extraction.mert_extractor import extract_mert_batch, release_mert
from feature_extraction.handcrafted_extended import extract_audio_features_mer
from training.trainer import compute_balanced_class_weights
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, inner_val_split

logger = logging.getLogger(__name__)


def _build_fc_fused(input_dim, num_classes=NUM_CLASSES, lr=MERT_LEARNING_RATE):
    import tensorflow as tf
    from tensorflow.keras import layers, Model, Input, regularizers
    inp = Input(shape=(input_dim,))
    x = layers.Dropout(0.3)(inp)
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-3))(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    model = Model(inp, out, name="FC_FUSED")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_e10(audio_dir=AUDIO_DIR, svm_c=5.0, lr_c=1.0, n_folds=N_FOLDS, n_repeats=1):
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from sklearn.model_selection import StratifiedKFold

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"E10_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E10", run_dir)

    logger.info("=" * 60)
    logger.info("E10: MERT-1024d ++ Handcrafted-307d -> SVM / LR / FC")
    logger.info(f"SVM C={svm_c} | LR C={lr_c} | MERT layer={MERT_LAYER}")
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
            logger.info(f"Preprocessed {i + 1}/{len(file_paths)}")

    X_audio = np.array(X_audio, dtype=np.float32)
    y_labels = np.array(y_labels)
    if y_labels.min() == 1:
        y_labels -= 1

    n_samples = len(y_labels)
    logger.info(f"Dataset: {n_samples} samples")
    logger.info(f"Class dist: {dict(sorted(Counter(y_labels).items()))}")

    # ── 1. MERT embeddings (1024-d) ──────────────────────────────
    logger.info("\nExtracting MERT embeddings (frozen, mean-of-all-layers)...")
    t0 = time.time()
    X_mert = extract_mert_batch(
        X_audio, sr=SAMPLE_RATE, layer=MERT_LAYER, batch_size=MERT_BATCH_SIZE
    )
    logger.info(f"MERT done: {X_mert.shape} in {(time.time()-t0)/60:.1f} min")
    release_mert()

    # ── 2. Handcrafted features (307-d) ──────────────────────────
    logger.info("\nExtracting handcrafted features (MFCC+Mel+Chroma+Tonnetz+...)...")
    t0 = time.time()
    # Get feature dim from first sample
    _sample = extract_audio_features_mer(X_audio[0], sr=SAMPLE_RATE)
    hc_dim = len(_sample)
    logger.info(f"HC feature dim: {hc_dim}")

    hc_list = [_sample]
    for i, wav in enumerate(X_audio[1:], start=1):
        try:
            hc_list.append(extract_audio_features_mer(wav, sr=SAMPLE_RATE))
        except Exception as e:
            logger.warning(f"Sample {i}: HC failed ({e}), filling zeros")
            hc_list.append(np.zeros(hc_dim, dtype=np.float32))
        if (i + 1) % 100 == 0:
            logger.info(f"  HC {i+1}/{n_samples}")

    X_hc = np.array(hc_list, dtype=np.float32)
    logger.info(f"HC done: {X_hc.shape} in {(time.time()-t0)/60:.1f} min")

    # ── 3. Fuse ───────────────────────────────────────────────────
    X_fused = np.concatenate([X_mert, X_hc], axis=1)
    fused_dim = X_fused.shape[1]
    logger.info(f"Fused: {X_mert.shape[1]}d (MERT) + {hc_dim}d (HC) = {fused_dim}d")

    dataset_stats = {
        "total_samples": n_samples,
        "class_distribution": {str(k): v for k, v in dict(sorted(Counter(y_labels).items())).items()},
        "mert_dim": int(X_mert.shape[1]),
        "hc_dim": hc_dim,
        "fused_dim": fused_dim,
    }

    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    folds_list = list(skf.split(X_fused, y_labels))
    all_results = {}

    # ── sklearn classifiers ───────────────────────────────────────
    sklearn_configs = {
        "LR_FUSED": LogisticRegression(
            C=lr_c, max_iter=1000, solver="lbfgs",
            class_weight="balanced", random_state=RANDOM_SEED,
        ),
        "SVM_FUSED": SVC(
            kernel="rbf", C=svm_c, gamma="scale",
            class_weight="balanced", probability=False, random_state=RANDOM_SEED,
        ),
    }

    for model_name, sk_model in sklearn_configs.items():
        logger.info(f"\n{'='*60}\nMODEL: {model_name}\n{'='*60}")
        fold_results, all_y_true, all_y_pred = [], [], []
        t_start = time.time()
        for fold, (train_idx, val_idx) in enumerate(folds_list):
            logger.info(f"\n--- Fold {fold + 1}/{n_total_folds} ---")
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_fused[train_idx])
            X_va = scaler.transform(X_fused[val_idx])
            clf = copy.deepcopy(sk_model)
            clf.fit(X_tr, y_labels[train_idx])
            y_pred = clf.predict(X_va)
            all_y_true.extend(y_labels[val_idx].tolist())
            all_y_pred.extend(y_pred.tolist())
            fm = compute_all_metrics(y_labels[val_idx], y_pred)
            report_dict = classification_report(
                y_labels[val_idx], y_pred, output_dict=True,
                labels=[0, 1, 2, 3, 4],
                target_names=["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"],
                zero_division=0,
            )
            fm["f1_per_class"] = {
                c: report_dict[c]["f1-score"]
                for c in ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]
            }
            fold_results.append(fm)
            logger.info(f"Fold {fold+1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}")
        mean_metrics = aggregate_fold_results(fold_results)
        all_results[model_name] = build_result_entry(
            model_name, "baseline", fold_results, mean_metrics,
            all_y_true, all_y_pred, [], time.time() - t_start,
        )
        save_partial_results(all_results, "E10", timestamp, results_dir=run_dir)
        logger.info(f"\n{model_name}: Acc={mean_metrics['accuracy_mean']:.4f}±{mean_metrics['accuracy_std']:.4f} | F1w={mean_metrics['f1_weighted_mean']:.4f}")
        visualize_after_training([], all_y_true, all_y_pred, model_name)

    # ── FC head ───────────────────────────────────────────────────
    keras_configs = {"FC_FUSED": {"builder": lambda: _build_fc_fused(fused_dim)}}

    for model_name, config in keras_configs.items():
        logger.info(f"\n{'='*60}\nMODEL: {model_name}\n{'='*60}")
        fold_results, all_y_true, all_y_pred, all_histories = [], [], [], []
        t_start = time.time()
        for fold, (train_idx, val_idx) in enumerate(folds_list):
            logger.info(f"\n--- Fold {fold + 1}/{n_total_folds} ---")
            # seed per fold + validation split INSIDE the training portion
            set_global_seed(RANDOM_SEED + fold)
            fit_idx, iv_idx = inner_val_split(train_idx, y_labels, fold)
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_fused[fit_idx])
            X_va = scaler.transform(X_fused[val_idx])
            X_iv = scaler.transform(X_fused[iv_idx])
            y_iv = y_labels[iv_idx]
            y_tr = y_labels[fit_idx]
            y_va = y_labels[val_idx]
            class_weights = compute_balanced_class_weights(y_tr)
            y_tr_cat = to_categorical(y_tr, NUM_CLASSES)
            y_iv_cat = to_categorical(y_iv, NUM_CLASSES)
            model = config["builder"]()
            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=30,
                    restore_best_weights=True, verbose=0,
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=REDUCE_LR_FACTOR,
                    patience=REDUCE_LR_PATIENCE, min_lr=REDUCE_LR_MIN, verbose=0,
                ),
            ]
            history = model.fit(
                X_tr, y_tr_cat,
                validation_data=(X_iv, y_iv_cat),
                batch_size=BATCH_SIZE,
                epochs=MERT_EPOCHS,
                callbacks=callbacks,
                class_weight=class_weights,
                verbose=0,
            )
            logger.info(f"Trained {len(history.epoch)} epochs")
            all_histories.append(history.history)
            y_pred = np.argmax(model.predict(X_va, verbose=0), axis=1)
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
                c: report_dict[c]["f1-score"]
                for c in ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]
            }
            fold_results.append(fm)
            logger.info(f"Fold {fold+1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}, F1m={fm['f1_macro']:.4f}")
            del model
            tf.keras.backend.clear_session()

        mean_metrics = aggregate_fold_results(fold_results)
        all_results[model_name] = build_result_entry(
            model_name, "baseline", fold_results, mean_metrics,
            all_y_true, all_y_pred, all_histories, time.time() - t_start,
        )
        save_partial_results(all_results, "E10", timestamp, results_dir=run_dir)
        logger.info(f"\n{'='*60}\nKET QUA {model_name}:")
        logger.info(f"  Accuracy:    {mean_metrics['accuracy_mean']:.4f} ± {mean_metrics['accuracy_std']:.4f}")
        logger.info(f"  F1 Weighted: {mean_metrics['f1_weighted_mean']:.4f} ± {mean_metrics['f1_weighted_std']:.4f}")
        logger.info(f"  F1 Macro:    {mean_metrics['f1_macro_mean']:.4f} ± {mean_metrics['f1_macro_std']:.4f}")
        visualize_after_training(all_histories, all_y_true, all_y_pred, model_name)

    all_model_names = list(sklearn_configs.keys()) + list(keras_configs.keys())
    visualize_comparison(all_results, all_model_names)

    serialize_and_save_results(
        all_results=all_results,
        approach_name="E10",
        timestamp=timestamp,
        extra_data={
            "dataset_stats": dataset_stats,
            "config": get_config_snapshot("E10", n_folds=n_folds, n_repeats=n_repeats),
        },
        results_dir=run_dir,
    )
    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E10: MERT + Handcrafted Fusion",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python e10_mert_handcrafted.py
  python e10_mert_handcrafted.py --svm_c 10
  python e10_mert_handcrafted.py --svm_c 1 --lr_c 0.5
        """,
    )
    parser.add_argument("--audio_dir", default=AUDIO_DIR)
    parser.add_argument("--svm_c", type=float, default=5.0, help="SVM RBF C (default=5.0)")
    parser.add_argument("--lr_c", type=float, default=1.0, help="LogReg C (default=1.0)")
    add_cv_args(parser)
    args = parser.parse_args()
    run_e10(audio_dir=args.audio_dir, svm_c=args.svm_c, lr_c=args.lr_c, n_folds=args.n_folds, n_repeats=args.n_repeats)
