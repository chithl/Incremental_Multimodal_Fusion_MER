"""
E16: CLAP-512d + MERT-1024d Hybrid Fusion

Two strategies:
  A. Feature concat: [CLAP_512 | MERT_1024] -> 1536-d -> LR / SVM / FC
  B. Score-level late fusion: avg(SVM_CLAP_proba, SVM_MERT_proba) -> argmax

Hypothesis: MERT captures music structure; CLAP captures semantic audio-text alignment.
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
    MERT_LAYER, MERT_LEARNING_RATE, MERT_EPOCHS, MERT_BATCH_SIZE,
)
from utils.data_loader import load_audio_dataset, setup_approach_logging, teardown_approach_logging
from utils.result_utils import (
    aggregate_fold_results, build_result_entry,
    serialize_and_save_results, save_partial_results, visualize_after_training, visualize_comparison,
)
from preprocessing.audio_preprocessing import filter_dataset_by_quality
from feature_extraction.mert_extractor import extract_mert_batch, release_mert
from feature_extraction.clap_extractor import extract_clap_batch, release_clap, CLAP_PRIMARY
from training.trainer import compute_balanced_class_weights
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import RepeatedStratifiedKFold
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, inner_val_split

logger = logging.getLogger(__name__)

CLAP_BATCH_SIZE = 16
CLASS_NAMES = ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]


def _fold_metrics(y_true, y_pred):
    fm = compute_all_metrics(y_true, y_pred)
    rd = classification_report(
        y_true, y_pred, output_dict=True,
        labels=[0, 1, 2, 3, 4], target_names=CLASS_NAMES, zero_division=0,
    )
    fm["f1_per_class"] = {c: rd[c]["f1-score"] for c in CLASS_NAMES}
    return fm


def _build_fc_concat(input_dim, num_classes=NUM_CLASSES, lr=MERT_LEARNING_RATE):
    import tensorflow as tf
    from tensorflow.keras import layers, Model, Input, regularizers
    inp = Input(shape=(input_dim,))
    x = layers.Dropout(0.3)(inp)
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-3))(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    model = Model(inp, out, name="FC_CONCAT")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _ckpt_save15(arr, name, ckpt_dir):
    path = os.path.join(ckpt_dir, f"{name}.npy")
    np.save(path, arr)
    logger.info(f"  checkpoint saved  : {name}.npy  {arr.shape}")


def _ckpt_load15(name, ckpt_dir):
    path = os.path.join(ckpt_dir, f"{name}.npy")
    if os.path.isfile(path):
        arr = np.load(path)
        logger.info(f"  checkpoint loaded : {name}.npy  {arr.shape}")
        return arr
    return None


def run_e16(audio_dir=AUDIO_DIR, clap_model=CLAP_PRIMARY, mert_layer=None, svm_c=5.0, lr_c=1.0,
                   n_folds=N_FOLDS, n_repeats=1, run_fc_concat=False):
    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)

    effective_layer = MERT_LAYER if mert_layer is None else mert_layer

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"E16_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E16", run_dir)

    from configs.config import CHECKPOINT_DIR
    ckpt_dir = os.path.join(CHECKPOINT_DIR, "E16")
    os.makedirs(ckpt_dir, exist_ok=True)

    logger.info("=" * 60)
    logger.info("E16: CLAP-512d + MERT-1024d Hybrid Fusion")
    logger.info(f"CLAP: {clap_model} | MERT layer: {effective_layer}")
    logger.info(f"SVM C={svm_c} | LR C={lr_c} | CV: {cv_desc}")
    logger.info(f"FC_CONCAT: {'enabled' if run_fc_concat else 'disabled (pass run_fc_concat=True to enable)'}")
    logger.info("Strategies: A) Feature-concat 1536-d | B) Score-level late fusion")
    logger.info("=" * 60)

    file_paths, labels = load_audio_dataset(audio_dir)
    # Single-pass quality filter — loads each file once and caches the audio
    file_paths, labels, _, X_audio = filter_dataset_by_quality(file_paths, labels, return_audio=True)

    y_labels = np.array(labels)
    if y_labels.min() == 1:
        y_labels -= 1

    n_samples = len(y_labels)
    logger.info(f"Dataset: {n_samples} samples, dist={dict(sorted(Counter(y_labels).items()))}")

    # ── 1. MERT embeddings (1024-d) — checkpoint ─────────────────
    logger.info("\nExtracting MERT embeddings (frozen, mean-of-all-layers)...")
    X_mert = _ckpt_load15("X_mert", ckpt_dir)
    if X_mert is None or X_mert.shape[0] != n_samples:
        t0 = time.time()
        X_mert = extract_mert_batch(
            X_audio, sr=SAMPLE_RATE, layer=effective_layer, batch_size=MERT_BATCH_SIZE
        )
        _ckpt_save15(X_mert, "X_mert", ckpt_dir)
        logger.info(f"MERT done: {X_mert.shape} in {(time.time()-t0)/60:.1f} min")
    release_mert()

    # ── 2. CLAP embeddings (512-d) — checkpoint ──────────────────
    logger.info("\nExtracting CLAP embeddings (resample to 48kHz)...")
    X_clap = _ckpt_load15("X_clap", ckpt_dir)
    if X_clap is None or X_clap.shape[0] != n_samples:
        t0 = time.time()
        X_clap = extract_clap_batch(
            X_audio, sr=SAMPLE_RATE, batch_size=CLAP_BATCH_SIZE, model_name=clap_model
        )
        _ckpt_save15(X_clap, "X_clap", ckpt_dir)
        logger.info(f"CLAP done: {X_clap.shape} in {(time.time()-t0)/60:.1f} min")
    release_clap()

    # ── 3. Concat -> 1536-d ───────────────────────────────────────
    X_concat = np.concatenate([X_clap, X_mert], axis=1)
    concat_dim = X_concat.shape[1]
    logger.info(f"Fused: {X_clap.shape[1]}d (CLAP) + {X_mert.shape[1]}d (MERT) = {concat_dim}d")

    dataset_stats = {
        "total_samples": n_samples,
        "class_distribution": {
            str(k): v for k, v in dict(sorted(Counter(y_labels).items())).items()
        },
        "clap_dim": int(X_clap.shape[1]),
        "mert_dim": int(X_mert.shape[1]),
        "concat_dim": concat_dim,
        "clap_model": clap_model,
        "mert_layer": str(effective_layer),
        "n_folds": n_folds,
        "n_repeats": n_repeats,
        "n_total_folds": n_total_folds,
    }

    folds_list = list(skf.split(X_concat, y_labels))
    all_results = {}

    # ── A. Feature-concat: LR + SVM on 1536-d ────────────────────
    sklearn_configs = {
        "LR_CONCAT": LogisticRegression(
            C=lr_c, max_iter=1000, solver="lbfgs",
            class_weight="balanced", random_state=RANDOM_SEED,
        ),
        "SVM_CONCAT": SVC(
            kernel="rbf", C=svm_c, gamma="scale",
            class_weight="balanced", probability=False, random_state=RANDOM_SEED,
        ),
    }

    for model_name, sk_model in sklearn_configs.items():
        logger.info(f"\n{'='*60}\nMODEL: {model_name}\n{'='*60}")
        fold_results, all_y_true, all_y_pred = [], [], []
        t_start = time.time()
        for fold, (train_idx, val_idx) in enumerate(folds_list):
            logger.info(f"\n--- Fold {fold+1}/{n_total_folds} ---")
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_concat[train_idx])
            X_va = scaler.transform(X_concat[val_idx])
            clf = copy.deepcopy(sk_model)
            clf.fit(X_tr, y_labels[train_idx])
            y_pred = clf.predict(X_va)
            all_y_true.extend(y_labels[val_idx].tolist())
            all_y_pred.extend(y_pred.tolist())
            fm = _fold_metrics(y_labels[val_idx], y_pred)
            fold_results.append(fm)
            logger.info(f"Fold {fold+1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}")
        mm = aggregate_fold_results(fold_results)
        all_results[model_name] = build_result_entry(
            model_name, "concat", fold_results, mm,
            all_y_true, all_y_pred, [], time.time() - t_start,
        )
        save_partial_results(all_results, "E16", timestamp, results_dir=run_dir)
        logger.info(
            f"\n{model_name}: Acc={mm['accuracy_mean']:.4f}+-{mm['accuracy_std']:.4f} "
            f"| F1w={mm['f1_weighted_mean']:.4f}"
        )
        visualize_after_training([], all_y_true, all_y_pred, model_name)

    # ── B. Score-level late fusion: avg(SVM_CLAP, SVM_MERT) proba ─
    logger.info(f"\n{'='*60}\nMODEL: SVM_LATEFUSION (avg proba)\n{'='*60}")
    svm_proto = SVC(
        kernel="rbf", C=svm_c, gamma="scale",
        class_weight="balanced", probability=True, random_state=RANDOM_SEED,
    )
    fold_results_lf, all_y_true_lf, all_y_pred_lf = [], [], []
    t_start = time.time()
    for fold, (train_idx, val_idx) in enumerate(folds_list):
        logger.info(f"\n--- Fold {fold+1}/{n_total_folds} ---")

        sc_c = StandardScaler()
        X_tr_c = sc_c.fit_transform(X_clap[train_idx])
        X_va_c = sc_c.transform(X_clap[val_idx])
        svm_clap = copy.deepcopy(svm_proto)
        svm_clap.fit(X_tr_c, y_labels[train_idx])
        proba_clap = svm_clap.predict_proba(X_va_c)

        sc_m = StandardScaler()
        X_tr_m = sc_m.fit_transform(X_mert[train_idx])
        X_va_m = sc_m.transform(X_mert[val_idx])
        svm_mert_clf = copy.deepcopy(svm_proto)
        svm_mert_clf.fit(X_tr_m, y_labels[train_idx])
        proba_mert = svm_mert_clf.predict_proba(X_va_m)

        y_pred = ((proba_clap + proba_mert) / 2.0).argmax(axis=1)
        all_y_true_lf.extend(y_labels[val_idx].tolist())
        all_y_pred_lf.extend(y_pred.tolist())
        fm = _fold_metrics(y_labels[val_idx], y_pred)
        fold_results_lf.append(fm)
        logger.info(f"Fold {fold+1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}")

    mm_lf = aggregate_fold_results(fold_results_lf)
    all_results["SVM_LATEFUSION"] = build_result_entry(
        "SVM_LATEFUSION", "latefusion",
        fold_results_lf, mm_lf,
        all_y_true_lf, all_y_pred_lf, [], time.time() - t_start,
    )
    save_partial_results(all_results, "E16", timestamp, results_dir=run_dir)
    logger.info(
        f"\nSVM_LATEFUSION: Acc={mm_lf['accuracy_mean']:.4f}+-{mm_lf['accuracy_std']:.4f} "
        f"| F1w={mm_lf['f1_weighted_mean']:.4f}"
    )
    visualize_after_training([], all_y_true_lf, all_y_pred_lf, "SVM_LATEFUSION")

    # ── C. FC head on 1536-d (optional) ──────────────────────────
    if run_fc_concat:
        import tensorflow as tf
        from tensorflow.keras.utils import to_categorical
        keras_cfgs = {"FC_CONCAT": {"builder": lambda: _build_fc_concat(concat_dim)}}
        for model_name, config in keras_cfgs.items():
            logger.info(f"\n{'='*60}\nMODEL: {model_name}\n{'='*60}")
            fold_results, all_y_true, all_y_pred, all_histories = [], [], [], []
            t_start = time.time()
            for fold, (train_idx, val_idx) in enumerate(folds_list):
                logger.info(f"\n--- Fold {fold+1}/{n_total_folds} ---")
                # seed per fold + validation split INSIDE the training portion
                set_global_seed(RANDOM_SEED + fold)
                fit_idx, iv_idx = inner_val_split(train_idx, y_labels, fold)
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_concat[fit_idx])
                X_va = scaler.transform(X_concat[val_idx])
                X_iv = scaler.transform(X_concat[iv_idx])
                y_iv = y_labels[iv_idx]
                y_tr, y_va = y_labels[fit_idx], y_labels[val_idx]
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
                fm = _fold_metrics(y_va, y_pred)
                fold_results.append(fm)
                logger.info(f"Fold {fold+1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}")
                del model
                tf.keras.backend.clear_session()

            mm = aggregate_fold_results(fold_results)
            all_results[model_name] = build_result_entry(
                model_name, "concat",
                fold_results, mm,
                all_y_true, all_y_pred, all_histories, time.time() - t_start,
            )
            save_partial_results(all_results, "E16", timestamp, results_dir=run_dir)
            logger.info(
                f"\nKET QUA {model_name}: Acc={mm['accuracy_mean']:.4f}+-{mm['accuracy_std']:.4f} "
                f"| F1w={mm['f1_weighted_mean']:.4f}"
            )
            visualize_after_training(all_histories, all_y_true, all_y_pred, model_name)
        fc_names = list(keras_cfgs.keys())
    else:
        logger.info("\nFC_CONCAT: skipped (run_fc_concat=False)")
        fc_names = []

    all_model_names = list(sklearn_configs.keys()) + ["SVM_LATEFUSION"] + fc_names
    visualize_comparison(all_results, all_model_names)

    serialize_and_save_results(
        all_results=all_results,
        approach_name="E16",
        timestamp=timestamp,
        extra_data={
            "dataset_stats": dataset_stats,
            "config": get_config_snapshot("E16", n_folds=n_folds, n_repeats=n_repeats),
        },
        results_dir=run_dir,
    )
    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E16: CLAP + MERT Fusion")
    parser.add_argument("--audio_dir", default=AUDIO_DIR)
    parser.add_argument("--clap_model", default=CLAP_PRIMARY)
    parser.add_argument("--mert_layer", default=None)
    parser.add_argument("--svm_c", type=float, default=5.0)
    parser.add_argument("--lr_c", type=float, default=1.0)
    parser.add_argument("--run_fc_concat", action="store_true",
                        help="Enable FC_CONCAT training (Keras model, disabled by default).")
    add_cv_args(parser)
    args = parser.parse_args()
    run_e16(
        audio_dir=args.audio_dir,
        clap_model=args.clap_model,
        mert_layer=args.mert_layer,
        svm_c=args.svm_c,
        lr_c=args.lr_c,
        n_folds=args.n_folds,
        n_repeats=args.n_repeats,
        run_fc_concat=args.run_fc_concat,
    )
