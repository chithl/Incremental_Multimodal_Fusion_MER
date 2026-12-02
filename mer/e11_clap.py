"""
E11: CLAP Audio Embeddings → SVM / LR / FC + Zero-Shot

CLAP (Contrastive Language-Audio Pretraining) maps audio and text into the same
512-d embedding space. Unlike MERT (music understanding pre-training), CLAP
is trained to align audio with natural language descriptions, including
emotion/mood descriptors → it may separate the MER clusters better.

Classifiers:
  1. CLAP_ZeroShot — zero-shot: cosine(audio_emb, text_emb_per_class), no training data
  2. LR_CLAP       — LogisticRegression on 512-d CLAP embeddings
  3. SVM_CLAP      — RBF SVM on 512-d CLAP embeddings
  4. FC_CLAP       — FC head 512→256→5

Ablation vs E9: same pipeline with CLAP-512d instead of MERT-1024d.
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
    MERT_LEARNING_RATE, MERT_EPOCHS,
)
from utils.data_loader import load_audio_dataset, setup_approach_logging, teardown_approach_logging
from utils.result_utils import (
    aggregate_fold_results, build_result_entry,
    serialize_and_save_results, save_partial_results, visualize_after_training, visualize_comparison,
)
from preprocessing.audio_preprocessing import preprocess_single_audio, filter_dataset_by_quality
from feature_extraction.clap_extractor import (
    extract_clap_batch, get_clap_text_embeddings, release_clap,
    CLAP_PRIMARY, CLAP_DIM,
)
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

CLAP_BATCH_SIZE = 16


def _build_fc_clap(input_dim=CLAP_DIM, num_classes=NUM_CLASSES, lr=MERT_LEARNING_RATE):
    import tensorflow as tf
    from tensorflow.keras import layers, Model, Input, regularizers
    inp = Input(shape=(input_dim,))
    x = layers.Dropout(0.3)(inp)
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-3))(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    model = Model(inp, out, name="FC_CLAP")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_e11(audio_dir=AUDIO_DIR, model_name=CLAP_PRIMARY, svm_c=5.0, lr_c=1.0, n_folds=N_FOLDS, n_repeats=1):
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from sklearn.model_selection import StratifiedKFold

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"E11_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E11", run_dir)

    logger.info("=" * 60)
    logger.info("E11: CLAP Audio Embeddings -> SVM / LR / FC + Zero-Shot")
    logger.info(f"CLAP model: {model_name}")
    logger.info(f"SVM C={svm_c} | LR C={lr_c}")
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

    # ── 1. Extract CLAP audio embeddings (512-d, L2-norm) ────────
    logger.info("\nExtracting CLAP audio embeddings (resampling to 48kHz internally)...")
    t0 = time.time()
    X_clap = extract_clap_batch(
        X_audio, sr=SAMPLE_RATE, batch_size=CLAP_BATCH_SIZE, model_name=model_name
    )
    logger.info(f"CLAP extraction done: {X_clap.shape} in {(time.time()-t0)/60:.1f} min")

    # ── 2. Zero-shot text embeddings ─────────────────────────────
    logger.info("\nComputing zero-shot text embeddings...")
    text_embeddings = get_clap_text_embeddings(model_name=model_name)  # (5, 512)
    logger.info(f"Text embeddings shape: {text_embeddings.shape}")
    release_clap()

    dataset_stats = {
        "total_samples": n_samples,
        "class_distribution": {str(k): v for k, v in dict(sorted(Counter(y_labels).items())).items()},
        "clap_model": model_name,
        "clap_dim": int(X_clap.shape[1]),
    }

    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    folds_list = list(skf.split(X_clap, y_labels))
    all_results = {}

    # ── A. Zero-Shot CLAP ─────────────────────────────────────────
    logger.info(f"\n{'='*60}\nZERO-SHOT CLAP (cosine similarity — no training)\n{'='*60}")
    fold_results_zs, all_y_true_zs, all_y_pred_zs = [], [], []
    t_start = time.time()
    # X_clap already L2-normalized from get_audio_features
    for fold, (train_idx, val_idx) in enumerate(folds_list):
        scores = X_clap[val_idx] @ text_embeddings.T  # (N_val, 5)
        y_pred = scores.argmax(axis=1)
        y_va = y_labels[val_idx]
        all_y_true_zs.extend(y_va.tolist())
        all_y_pred_zs.extend(y_pred.tolist())
        fm = compute_all_metrics(y_va, y_pred)
        rd = classification_report(y_va, y_pred, output_dict=True,
            labels=[0,1,2,3,4], target_names=["Dynamic","Happy","Sad","Relaxing","Anxious"], zero_division=0)
        fm["f1_per_class"] = {c: rd[c]["f1-score"] for c in ["Dynamic","Happy","Sad","Relaxing","Anxious"]}
        fold_results_zs.append(fm)
        logger.info(f"  Fold {fold+1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}")
    mm_zs = aggregate_fold_results(fold_results_zs)
    all_results["CLAP_ZeroShot"] = build_result_entry(
        "CLAP_ZeroShot", "zeroshot", fold_results_zs, mm_zs,
        all_y_true_zs, all_y_pred_zs, [], time.time()-t_start,
    )
    save_partial_results(all_results, "E11", timestamp, results_dir=run_dir)
    logger.info(f"\nZero-Shot: Acc={mm_zs['accuracy_mean']:.4f}±{mm_zs['accuracy_std']:.4f} | F1w={mm_zs['f1_weighted_mean']:.4f}")
    visualize_after_training([], all_y_true_zs, all_y_pred_zs, "CLAP_ZeroShot")

    # ── B. Supervised SVM / LR ────────────────────────────────────
    sklearn_configs = {
        "LR_CLAP": LogisticRegression(
            C=lr_c, max_iter=1000, solver="lbfgs",
            class_weight="balanced", random_state=RANDOM_SEED,
        ),
        "SVM_CLAP": SVC(
            kernel="rbf", C=svm_c, gamma="scale",
            class_weight="balanced", probability=False, random_state=RANDOM_SEED,
        ),
    }

    for model_name_clf, sk_model in sklearn_configs.items():
        logger.info(f"\n{'='*60}\nMODEL: {model_name_clf}\n{'='*60}")
        fold_results, all_y_true, all_y_pred = [], [], []
        t_start = time.time()
        for fold, (train_idx, val_idx) in enumerate(folds_list):
            logger.info(f"\n--- Fold {fold+1}/{n_total_folds} ---")
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_clap[train_idx])
            X_va = scaler.transform(X_clap[val_idx])
            clf = copy.deepcopy(sk_model)
            clf.fit(X_tr, y_labels[train_idx])
            y_pred = clf.predict(X_va)
            all_y_true.extend(y_labels[val_idx].tolist())
            all_y_pred.extend(y_pred.tolist())
            fm = compute_all_metrics(y_labels[val_idx], y_pred)
            rd = classification_report(y_labels[val_idx], y_pred, output_dict=True,
                labels=[0,1,2,3,4], target_names=["Dynamic","Happy","Sad","Relaxing","Anxious"], zero_division=0)
            fm["f1_per_class"] = {c: rd[c]["f1-score"] for c in ["Dynamic","Happy","Sad","Relaxing","Anxious"]}
            fold_results.append(fm)
            logger.info(f"Fold {fold+1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}")
        mm = aggregate_fold_results(fold_results)
        all_results[model_name_clf] = build_result_entry(
            model_name_clf, "baseline", fold_results, mm,
            all_y_true, all_y_pred, [], time.time()-t_start,
        )
        save_partial_results(all_results, "E11", timestamp, results_dir=run_dir)
        logger.info(f"\n{model_name_clf}: Acc={mm['accuracy_mean']:.4f}±{mm['accuracy_std']:.4f} | F1w={mm['f1_weighted_mean']:.4f}")
        visualize_after_training([], all_y_true, all_y_pred, model_name_clf)

    # ── C. FC head ────────────────────────────────────────────────
    keras_configs = {"FC_CLAP": {"builder": lambda: _build_fc_clap(X_clap.shape[1])}}
    for kname, config in keras_configs.items():
        logger.info(f"\n{'='*60}\nMODEL: {kname}\n{'='*60}")
        fold_results, all_y_true, all_y_pred, all_histories = [], [], [], []
        t_start = time.time()
        for fold, (train_idx, val_idx) in enumerate(folds_list):
            logger.info(f"\n--- Fold {fold+1}/{n_total_folds} ---")
            # seed per fold + validation split INSIDE the training portion
            set_global_seed(RANDOM_SEED + fold)
            fit_idx, iv_idx = inner_val_split(train_idx, y_labels, fold)
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_clap[fit_idx])
            X_va = scaler.transform(X_clap[val_idx])
            X_iv = scaler.transform(X_clap[iv_idx])
            y_iv = y_labels[iv_idx]
            y_tr, y_va = y_labels[fit_idx], y_labels[val_idx]
            class_weights = compute_balanced_class_weights(y_tr)
            y_tr_cat = to_categorical(y_tr, NUM_CLASSES)
            y_iv_cat = to_categorical(y_iv, NUM_CLASSES)
            model = config["builder"]()
            callbacks = [
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=30,
                    restore_best_weights=True, verbose=0),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=REDUCE_LR_FACTOR,
                    patience=REDUCE_LR_PATIENCE, min_lr=REDUCE_LR_MIN, verbose=0),
            ]
            history = model.fit(X_tr, y_tr_cat, validation_data=(X_iv, y_iv_cat),
                batch_size=BATCH_SIZE, epochs=MERT_EPOCHS, callbacks=callbacks,
                class_weight=class_weights, verbose=0)
            logger.info(f"Trained {len(history.epoch)} epochs")
            all_histories.append(history.history)
            y_pred = np.argmax(model.predict(X_va, verbose=0), axis=1)
            all_y_true.extend(y_va.tolist())
            all_y_pred.extend(y_pred.tolist())
            fm = compute_all_metrics(y_va, y_pred)
            rd = classification_report(y_va, y_pred, output_dict=True,
                labels=[0,1,2,3,4], target_names=["Dynamic","Happy","Sad","Relaxing","Anxious"], zero_division=0)
            fm["f1_per_class"] = {c: rd[c]["f1-score"] for c in ["Dynamic","Happy","Sad","Relaxing","Anxious"]}
            fold_results.append(fm)
            logger.info(f"Fold {fold+1}: Acc={fm['accuracy']:.4f}, F1w={fm['f1_weighted']:.4f}, F1m={fm['f1_macro']:.4f}")
            del model
            tf.keras.backend.clear_session()
        mm = aggregate_fold_results(fold_results)
        all_results[kname] = build_result_entry(kname, "baseline", fold_results, mm,
            all_y_true, all_y_pred, all_histories, time.time()-t_start)
        save_partial_results(all_results, "E11", timestamp, results_dir=run_dir)
        logger.info(f"\n{'='*60}\nKET QUA {kname}:")
        logger.info(f"  Accuracy:    {mm['accuracy_mean']:.4f} ± {mm['accuracy_std']:.4f}")
        logger.info(f"  F1 Weighted: {mm['f1_weighted_mean']:.4f} ± {mm['f1_weighted_std']:.4f}")
        logger.info(f"  F1 Macro:    {mm['f1_macro_mean']:.4f} ± {mm['f1_macro_std']:.4f}")
        visualize_after_training(all_histories, all_y_true, all_y_pred, kname)

    all_model_names = ["CLAP_ZeroShot"] + list(sklearn_configs.keys()) + list(keras_configs.keys())
    visualize_comparison(all_results, all_model_names)

    serialize_and_save_results(
        all_results=all_results,
        approach_name="E11",
        timestamp=timestamp,
        extra_data={"dataset_stats": dataset_stats, "config": get_config_snapshot("E11", n_folds=n_folds, n_repeats=n_repeats)},
        results_dir=run_dir,
    )
    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E11: CLAP Audio Embeddings → SVM / LR / FC + Zero-Shot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python e11_clap.py
  python e11_clap.py --svm_c 10
  python e11_clap.py --model_name laion/clap-htsat-unfused
        """,
    )
    parser.add_argument("--audio_dir", default=AUDIO_DIR)
    parser.add_argument("--model_name", default=CLAP_PRIMARY,
                        help="CLAP model HuggingFace ID")
    parser.add_argument("--svm_c", type=float, default=5.0)
    parser.add_argument("--lr_c", type=float, default=1.0)
    add_cv_args(parser)
    args = parser.parse_args()
    run_e11(
        audio_dir=args.audio_dir,
        model_name=args.model_name,
        svm_c=args.svm_c,
        lr_c=args.lr_c,
        n_folds=args.n_folds,
        n_repeats=args.n_repeats,
)
