"""
E14: End-to-End Fine-tuning MERT-v1-95M for Music Emotion Recognition

Strategy:
  - Backbone: m-a-p/MERT-v1-95M (95M params, 12 transformer layers, 768-d hidden)
  - Freeze: CNN feature extractor + first n_freeze transformer layers (default 10/12)
  - Train: last 2 transformer layers + Dropout(0.3) + Linear(768, 5) head
  - Input: 5-second random windows per clip during training (375 MERT frames vs
    2100 for full 28s clips — 5.6× faster, fits T4 with batch_size=4)
  - Validation: full clip, sliding 5s windows (hop=2.5s) → mean logits → argmax
  - AdamW (lr=2e-5, weight_decay=0.01) with cosine LR + 10% warmup
  - Mixed precision fp16, max 20 epochs, early stopping patience=7

Why 5s windows:
  MERT uses self-attention over all time frames. At 24kHz / 320 stride = 75 fps:
    28s → 2100 frames  (O(2100²) = 4.4M per attention op)
     5s →  375 frames  (O(375²) = 141K per attention op) — 31× less compute per batch

Hypothesis: Domain-adapted MERT-95M, even smaller, can match or exceed frozen
  embeddings because task-specific fine-tuning compensates for model size.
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

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import Dataset, DataLoader

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from configs.config import (
    get_config_snapshot,
    AUDIO_DIR, SAMPLE_RATE, NUM_CLASSES, N_FOLDS, RANDOM_SEED,
    RESULTS_DIR,
)
from utils.data_loader import load_audio_dataset, setup_approach_logging, teardown_approach_logging
from utils.result_utils import (
    aggregate_fold_results, build_result_entry,
    serialize_and_save_results, save_partial_results, visualize_after_training, visualize_comparison,
)
from preprocessing.audio_preprocessing import preprocess_single_audio, filter_dataset_by_quality
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, inner_val_split

logger = logging.getLogger(__name__)

MERT_95M_ID = "m-a-p/MERT-v1-95M"
MERT_95M_SR = 24000
CLASS_NAMES = ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]
WINDOW_SEC = 5.0
VAL_HOP_SEC = 2.5


# ── Model ─────────────────────────────────────────────────────────────────────

class MERTForMER(nn.Module):
    """MERT-v1-95M backbone with partial freeze + classification head."""

    def __init__(self, model_name=MERT_95M_ID, num_classes=NUM_CLASSES, n_freeze=10):
        super().__init__()
        from transformers import AutoModel

        logger.info(f"Loading {model_name} (trust_remote_code=True)...")
        self.mert = AutoModel.from_pretrained(model_name, trust_remote_code=True)

        # Always freeze CNN feature extractor
        for p in self.mert.feature_extractor.parameters():
            p.requires_grad = False
        if hasattr(self.mert, "feature_projection"):
            for p in self.mert.feature_projection.parameters():
                p.requires_grad = False

        # Freeze first n_freeze transformer layers
        n_layers = len(self.mert.encoder.layers)
        n_to_freeze = min(n_freeze, n_layers)
        for i, layer in enumerate(self.mert.encoder.layers):
            if i < n_to_freeze:
                for p in layer.parameters():
                    p.requires_grad = False
        logger.info(f"  Froze {n_to_freeze}/{n_layers} transformer layers")

        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in self.parameters())
        logger.info(f"  Trainable: {n_trainable:,} / {n_total:,} ({100*n_trainable/n_total:.1f}%)")

        hidden_size = self.mert.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, input_values):
        outputs = self.mert(input_values=input_values, output_hidden_states=False)
        # Mean pool over time frames → [B, hidden]
        emb = outputs.last_hidden_state.mean(dim=1)
        return self.head(emb)  # [B, num_classes]


# ── Dataset ───────────────────────────────────────────────────────────────────

class WindowDataset(Dataset):
    """
    For training: sample a random 5s window per clip.
    For val: use the center 5s window (deterministic for early stopping).
    """

    def __init__(self, X_24k, y_labels, window_samples, mode="train"):
        self.X = X_24k
        self.y = y_labels
        self.window = window_samples
        self.mode = mode

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        wav = self.X[idx]
        label = self.y[idx]

        if len(wav) >= self.window:
            if self.mode == "train":
                max_start = len(wav) - self.window
                start = int(np.random.randint(0, max_start + 1))
            else:
                start = (len(wav) - self.window) // 2
            wav = wav[start : start + self.window]
        else:
            wav = np.pad(wav, (0, self.window - len(wav)))

        return wav.astype(np.float32), int(label)


def _make_collate(processor):
    def collate_fn(batch):
        wavs, labels = zip(*batch)
        inputs = processor(
            [np.array(w) for w in wavs],
            sampling_rate=MERT_95M_SR,
            return_tensors="pt",
            padding=True,
        )
        return inputs.input_values, torch.tensor(labels, dtype=torch.long)
    return collate_fn


# ── Training ──────────────────────────────────────────────────────────────────

def _train_fold(
    model, train_loader, val_loader, device,
    lr, weight_decay, max_epochs, patience,
    y_train_labels,
):
    from transformers import get_cosine_schedule_with_warmup

    # Class-weighted loss to handle imbalance
    class_counts = Counter(y_train_labels.tolist())
    max_count = max(class_counts.values())
    weights = torch.FloatTensor(
        [max_count / class_counts.get(i, 1) for i in range(NUM_CLASSES)]
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=weight_decay,
    )
    total_steps = max_epochs * len(train_loader)
    warmup_steps = max(1, int(0.1 * total_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = GradScaler()

    best_val_acc = -1.0
    best_state = None
    patience_count = 0

    for epoch in range(max_epochs):
        # ── train ──────────────────────────────────────────────
        model.train()
        total_loss = 0.0
        n_steps = 0
        for input_values, labels in train_loader:
            input_values = input_values.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()

            with autocast():
                logits = model(input_values)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            n_steps += 1

        # ── val (center windows, fast) ─────────────────────────
        model.eval()
        all_pred, all_true = [], []
        with torch.no_grad():
            for input_values, labels in val_loader:
                input_values = input_values.to(device)
                with autocast():
                    logits = model(input_values)
                all_pred.extend(logits.argmax(dim=1).cpu().tolist())
                all_true.extend(labels.tolist())

        val_acc = (np.array(all_pred) == np.array(all_true)).mean()
        avg_loss = total_loss / max(n_steps, 1)
        logger.info(
            f"  Epoch {epoch+1:2d}: loss={avg_loss:.4f}, val_acc(center-win)={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                logger.info(f"  Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(best_state)
    return model, best_val_acc


# ── Evaluation ────────────────────────────────────────────────────────────────

def _eval_full_clips(model, X_val_24k, processor, device):
    """
    Predict on full clips using sliding windows.
    Averages logits over all windows → argmax.
    """
    model.eval()
    window = int(WINDOW_SEC * MERT_95M_SR)
    hop = int(VAL_HOP_SEC * MERT_95M_SR)
    y_pred = []

    with torch.no_grad():
        for wav in X_val_24k:
            # Build sliding windows
            windows = []
            start = 0
            while start + window <= len(wav):
                windows.append(wav[start : start + window])
                start += hop
            if not windows:
                windows = [wav]

            # Batch inference
            inputs = processor(
                [np.array(w, dtype=np.float32) for w in windows],
                sampling_rate=MERT_95M_SR,
                return_tensors="pt",
                padding=True,
            )
            input_values = inputs.input_values.to(device)
            with autocast():
                logits = model(input_values)  # [N_wins, 5]

            pred = logits.mean(dim=0).argmax().item()
            y_pred.append(pred)

    return np.array(y_pred)


def _fold_metrics(y_true, y_pred):
    fm = compute_all_metrics(y_true, y_pred)
    rd = classification_report(
        y_true, y_pred, output_dict=True,
        labels=[0, 1, 2, 3, 4], target_names=CLASS_NAMES, zero_division=0,
    )
    fm["f1_per_class"] = {c: rd[c]["f1-score"] for c in CLASS_NAMES}
    return fm


# ── Main ──────────────────────────────────────────────────────────────────────

def run_e14(
    audio_dir=AUDIO_DIR,
    n_freeze=10,
    lr=2e-5,
    weight_decay=0.01,
    window_sec=WINDOW_SEC,
    batch_size=4,
    max_epochs=20,
    patience=7,
    n_folds=N_FOLDS,
    n_repeats=1,
):
    import librosa
    from transformers import AutoProcessor

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"E14_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E14", run_dir)

    logger.info("=" * 60)
    logger.info("E14: E2E Fine-tuning MERT-v1-95M")
    logger.info(f"  Model: {MERT_95M_ID}")
    logger.info(f"  Freeze: {n_freeze}/12 transformer layers")
    logger.info(f"  lr={lr} | weight_decay={weight_decay} | batch={batch_size}")
    logger.info(f"  window={window_sec}s | max_epochs={max_epochs} | patience={patience}")
    logger.info("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    # ── Load & preprocess ──────────────────────────────────────
    logger.info("Loading MERT processor...")
    processor = AutoProcessor.from_pretrained(MERT_95M_ID, trust_remote_code=True)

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

    y_labels = np.array(y_labels)
    if y_labels.min() == 1:
        y_labels -= 1
    n_samples = len(y_labels)
    logger.info(f"Dataset: {n_samples} samples, dist={dict(sorted(Counter(y_labels).items()))}")

    # ── Resample 22050 → 24000 Hz (once, cached in memory) ────
    logger.info(f"Resampling {n_samples} clips: {SAMPLE_RATE} Hz → {MERT_95M_SR} Hz...")
    t0 = time.time()
    X_audio_24k = np.array([
        librosa.resample(wav.astype(np.float32), orig_sr=SAMPLE_RATE, target_sr=MERT_95M_SR)
        for wav in X_audio
    ])
    logger.info(f"Resampled: {X_audio_24k.shape} in {(time.time()-t0)/60:.1f} min")
    del X_audio

    window_samples = int(window_sec * MERT_95M_SR)
    val_hop_samples = int(VAL_HOP_SEC * MERT_95M_SR)
    logger.info(f"Window: {window_samples} samples ({window_sec}s), Val hop: {val_hop_samples} samples")

    dataset_stats = {
        "total_samples": n_samples,
        "class_distribution": {
            str(k): v for k, v in dict(sorted(Counter(y_labels).items())).items()
        },
        "mert_model": MERT_95M_ID,
        "n_freeze": n_freeze,
        "n_transformer_layers": 12,
        "window_sec": window_sec,
        "val_hop_sec": VAL_HOP_SEC,
        "lr": lr,
        "batch_size": batch_size,
    }

    # ── 5-fold CV ──────────────────────────────────────────────
    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    folds_list = list(skf.split(X_audio_24k, y_labels))
    all_results = {}
    fold_results = []
    all_y_true = []
    all_y_pred = []
    t_total_start = time.time()
    collate_fn = _make_collate(processor)

    for fold_idx, (train_idx, val_idx) in enumerate(folds_list):
        logger.info(f"\n{'='*60}")
        logger.info(f"FOLD {fold_idx+1}/{n_total_folds}  (train={len(train_idx)}, val={len(val_idx)})")
        logger.info("=" * 60)

        # seed per fold + validation split INSIDE the training portion:
        # epoch selection (val accuracy) on iv_idx; the test fold val_idx is used only for scoring.
        set_global_seed(RANDOM_SEED + fold_idx)
        fit_idx, iv_idx = inner_val_split(train_idx, y_labels, fold_idx)
        X_tr = X_audio_24k[fit_idx]
        y_tr = y_labels[fit_idx]
        X_iv = X_audio_24k[iv_idx]
        y_iv = y_labels[iv_idx]
        X_va = X_audio_24k[val_idx]
        y_va = y_labels[val_idx]

        train_ds = WindowDataset(X_tr, y_tr, window_samples, mode="train")
        val_ds = WindowDataset(X_iv, y_iv, window_samples, mode="val")
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            collate_fn=collate_fn, num_workers=0, pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size * 2, shuffle=False,
            collate_fn=collate_fn, num_workers=0, pin_memory=True,
        )

        # Load fresh model for each fold
        model = MERTForMER(MERT_95M_ID, num_classes=NUM_CLASSES, n_freeze=n_freeze)
        model = model.to(device)

        t_fold = time.time()
        model, best_val_acc = _train_fold(
            model, train_loader, val_loader, device,
            lr, weight_decay, max_epochs, patience, y_tr,
        )
        logger.info(f"Fold {fold_idx+1} training done in {(time.time()-t_fold)/60:.1f} min")
        logger.info(f"Best inner-val acc (center-window, during training): {best_val_acc:.4f}")

        # Final evaluation on full clips with sliding windows
        logger.info("Evaluating on full clips (sliding windows)...")
        y_pred_fold = _eval_full_clips(model, X_va, processor, device)

        fm = _fold_metrics(y_va, y_pred_fold)
        fold_results.append(fm)
        all_y_true.extend(y_va.tolist())
        all_y_pred.extend(y_pred_fold.tolist())

        logger.info(
            f"Fold {fold_idx+1} final: Acc={fm['accuracy']:.4f}, "
            f"F1w={fm['f1_weighted']:.4f}, F1m={fm['f1_macro']:.4f}"
        )

        del model
        torch.cuda.empty_cache()

    # ── Aggregate ──────────────────────────────────────────────
    mm = aggregate_fold_results(fold_results)
    all_results["MERT95M_FT"] = build_result_entry(
        "MERT95M_FT", "finetune",
        fold_results, mm,
        all_y_true, all_y_pred, [], time.time() - t_total_start,
    )
    save_partial_results(all_results, "E14", timestamp, results_dir=run_dir)
    logger.info("\n" + "=" * 60)
    logger.info("KET QUA E14 — MERT95M_FT (E2E fine-tune)")
    logger.info(f"  Accuracy:    {mm['accuracy_mean']:.4f} ± {mm['accuracy_std']:.4f}")
    logger.info(f"  F1 Weighted: {mm['f1_weighted_mean']:.4f} ± {mm['f1_weighted_std']:.4f}")
    logger.info(f"  F1 Macro:    {mm['f1_macro_mean']:.4f} ± {mm['f1_macro_std']:.4f}")
    logger.info("=" * 60)
    visualize_after_training([], all_y_true, all_y_pred, "MERT95M_FT")
    visualize_comparison(all_results, ["MERT95M_FT"])

    serialize_and_save_results(
        all_results=all_results,
        approach_name="E14",
        timestamp=timestamp,
        extra_data={
            "dataset_stats": dataset_stats,
            "config": get_config_snapshot("E14", n_folds=n_folds, n_repeats=n_repeats),
        },
        results_dir=run_dir,
    )
    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E14: E2E Fine-tuning MERT-v1-95M",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python e14_mert_finetune.py
  python e14_mert_finetune.py --n_freeze 10 --lr 2e-5
  python e14_mert_finetune.py --n_freeze 12  # head-only (linear probe)
  python e14_mert_finetune.py --n_freeze 8 --batch_size 2
        """,
    )
    parser.add_argument("--audio_dir", default=AUDIO_DIR)
    parser.add_argument("--n_freeze", type=int, default=10,
                        help="# transformer layers to freeze (0–12). Default 10 = train last 2")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--window_sec", type=float, default=5.0,
                        help="Audio window length in seconds (default 5.0)")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=7)
    add_cv_args(parser)
    args = parser.parse_args()
    run_e14(
        audio_dir=args.audio_dir,
        n_freeze=args.n_freeze,
        lr=args.lr,
        weight_decay=args.weight_decay,
        window_sec=args.window_sec,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        n_folds=args.n_folds,
        n_repeats=args.n_repeats,
)
