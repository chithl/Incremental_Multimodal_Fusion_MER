"""
E12: CLAP LoRA Fine-tuning for Music Emotion Recognition

Strategy:
  - Backbone: laion/larger_clap_general (ClapModel, ~350M params)
  - Apply manual LoRA (r=8, alpha=16) to HTSAT audio encoder attention layers
    (ClapAudioSelfAttention: "query", "value" Linear modules)
  - Freeze: entire text_model + backbone weights (only LoRA adapters trainable)
  - Trainable: LoRA A/B in audio_model + audio_projection + head
  - Head: Dropout(0.3) + Linear(512 → 5)
  - Input: full clips resampled to 48kHz (CLAP native SR), ClapProcessor mel-spec
  - 5-fold Stratified CV; fine-tune per fold independently

Why LoRA on CLAP:
  Fine-tuning CLAP adapts its audio-language embedding space to MIREX MER labels.

Models evaluated per fold:
  CLAP_FT_HEAD     — fine-tuned CLAP + LoRA + head (E2E classification)
  CLAP_FT_SVM      — fine-tuned CLAP embeddings (512-d) → SVM-RBF
  CLAP_FT_MERT_SVM — [fine-tuned CLAP (512-d) | frozen MERT (1024-d)] → SVM-RBF


Runtime estimate: ~90–120 min on T4 GPU
  MERT extraction: ~12 min (once)
  CLAP fine-tune/fold: ~8–12 min × 5 folds
  SVM fitting: < 1 min per fold
"""

import copy
import os
import sys
import argparse
import numpy as np
import logging
import time
import math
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
    AUDIO_DIR, SAMPLE_RATE,
    NUM_CLASSES, N_FOLDS, RANDOM_SEED,
    RESULTS_DIR,
    MERT_LAYER, MERT_BATCH_SIZE,
    CLAP_MODEL_ID, CLAP_SOURCE,
)
from utils.data_loader import load_audio_dataset, setup_approach_logging, teardown_approach_logging
from utils.result_utils import (
    aggregate_fold_results, build_result_entry,
    serialize_and_save_results, save_partial_results, visualize_after_training, visualize_comparison,
)
from preprocessing.audio_preprocessing import preprocess_single_audio, filter_dataset_by_quality
from feature_extraction.mert_extractor import extract_mert_batch, release_mert
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, inner_val_split

logger = logging.getLogger(__name__)

CLASS_NAMES = ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]

# CLAP_MODEL_ID  — standard id, used only for logging and in the result JSON.
# CLAP_SOURCE    — the source actually loaded: a local directory if there is one (Kaggle dataset / env var),
#                  otherwise CLAP_MODEL_ID itself. Exactly as
#                  feature_extraction/clap_extractor.py does, so that E12 respects
#                  FORCE_LOCAL_MODELS instead of silently downloading from HuggingFace.
CLAP_SR = 48000

# LoRA hyper-params
LORA_R       = 8
LORA_ALPHA   = 16
LORA_DROPOUT = 0.1
# HTSAT Swin attention uses ClapAudioSelfAttention.query / .value
LORA_TARGETS = ["query", "value"]

# Training
LR_LORA      = 2e-5   # conservative for audio transformer adapters
LR_HEAD      = 1e-3
WEIGHT_DECAY = 0.01
MAX_EPOCHS   = 15
BATCH_SIZE   = 8
PATIENCE     = 5

SVM_C        = 5.0
MODEL_NAMES  = ["CLAP_FT_HEAD", "CLAP_FT_SVM", "CLAP_FT_MERT_SVM"]


# ── LoRA ──────────────────────────────────────────────────────────────────────

class _LoRALinear(nn.Module):
    def __init__(self, linear, r, alpha, dropout_p):
        super().__init__()
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False
        d_out, d_in = linear.weight.shape
        self.lora_A = nn.Parameter(torch.empty(r, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout_p) if dropout_p > 0 else nn.Identity()

    def forward(self, x):
        return self.linear(x) + (self.drop(x) @ self.lora_A.T @ self.lora_B.T) * self.scale


def _apply_lora_to_audio(audio_model, targets=LORA_TARGETS, r=LORA_R, alpha=LORA_ALPHA, drop=LORA_DROPOUT):
    """
    Freeze all audio_model params, then wrap target nn.Linear modules with LoRA.
    Returns (modified audio_model, n_replaced).
    """
    for p in audio_model.parameters():
        p.requires_grad = False

    n_replaced = 0
    for full_name, module in list(audio_model.named_modules()):
        child = full_name.rsplit(".", 1)[-1] if "." in full_name else full_name
        if isinstance(module, nn.Linear) and child in targets:
            parts = full_name.split(".")
            parent = audio_model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], _LoRALinear(module, r, alpha, drop))
            n_replaced += 1

    if n_replaced == 0:
        linear_names = sorted({
            n.rsplit(".", 1)[-1] if "." in n else n
            for n, m in audio_model.named_modules() if isinstance(m, nn.Linear)
        })
        logger.warning(
            f"LoRA: no layers matched {targets}. "
            f"Available names (first 20): {linear_names[:20]}"
        )
        # Fallback: unfreeze the last HTSAT stage for gradient flow
        if hasattr(audio_model, "audio_encoder") and hasattr(audio_model.audio_encoder, "layers"):
            last = audio_model.audio_encoder.layers[-1]
            for p in last.parameters():
                p.requires_grad = True
            n_replaced = sum(1 for _ in last.modules() if isinstance(_, nn.Linear))
            logger.warning(f"Fallback: unfreezing last HTSAT stage ({n_replaced} layers)")
        else:
            logger.warning("Fallback: unfreezing all audio_model parameters")
            for p in audio_model.parameters():
                p.requires_grad = True

    trainable = sum(p.numel() for p in audio_model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in audio_model.parameters())
    logger.info(
        f"LoRA applied: {n_replaced} layers | "
        f"audio_model trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)"
    )
    return audio_model, n_replaced


# ── Model wrapper ──────────────────────────────────────────────────────────────

class ClapForMER(nn.Module):
    """
    CLAP audio encoder (with LoRA) + audio_projection + classification head.
    text_model is not loaded / used.
    """

    def __init__(self, clap_model, num_classes=NUM_CLASSES):
        super().__init__()
        self.audio_model      = clap_model.audio_model
        self.audio_projection = clap_model.audio_projection  # Linear(hidden, 512)
        # Projection is trainable (not frozen by LoRA routine above)
        for p in self.audio_projection.parameters():
            p.requires_grad = True
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, input_features, is_longer=None):
        kw = {"input_features": input_features}
        if is_longer is not None:
            kw["is_longer"] = is_longer
        audio_out = self.audio_model(**kw)
        emb = self.audio_projection(audio_out.pooler_output)  # (B, 512)
        return self.head(emb)                                  # (B, C)

    @torch.no_grad()
    def get_embeddings(self, input_features, is_longer=None):
        kw = {"input_features": input_features}
        if is_longer is not None:
            kw["is_longer"] = is_longer
        audio_out = self.audio_model(**kw)
        return self.audio_projection(audio_out.pooler_output)  # (B, 512)


# ── Dataset / collate ─────────────────────────────────────────────────────────

class ClapDataset(Dataset):
    def __init__(self, X_48k, y):
        self.X = X_48k
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx].astype(np.float32), int(self.y[idx])


def _make_collate(processor):
    def collate_fn(batch):
        wavs, labels = zip(*batch)
        inputs = processor(
            audio=[np.array(w) for w in wavs],
            sampling_rate=CLAP_SR,
            return_tensors="pt",
            padding=True,
        )
        feats     = inputs["input_features"]
        is_longer = inputs.get("is_longer")
        return feats, is_longer, torch.tensor(labels, dtype=torch.long)
    return collate_fn


# ── Training ──────────────────────────────────────────────────────────────────

def _train_fold(model, train_loader, val_loader, device, y_train):
    from transformers import get_cosine_schedule_with_warmup

    counts = Counter(y_train.tolist())
    max_c  = max(counts.values())
    weights = torch.FloatTensor([max_c / counts.get(i, 1) for i in range(NUM_CLASSES)]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    params = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "head" not in n],
         "lr": LR_LORA},
        {"params": model.head.parameters(), "lr": LR_HEAD},
    ]
    optimizer = torch.optim.AdamW(params, weight_decay=WEIGHT_DECAY)
    total_steps   = MAX_EPOCHS * len(train_loader)
    warmup_steps  = max(1, int(0.1 * total_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = GradScaler()

    best_val_acc = -1.0
    best_state   = None
    patience_cnt = 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        total_loss, n_steps = 0.0, 0
        for feats, is_longer, labels in train_loader:
            feats  = feats.to(device)
            labels = labels.to(device)
            if is_longer is not None:
                is_longer = is_longer.to(device)
            optimizer.zero_grad()
            with autocast():
                logits = model(feats, is_longer)
                loss   = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()
            n_steps    += 1

        # Validation
        model.eval()
        all_pred, all_true = [], []
        with torch.no_grad():
            for feats, is_longer, labels in val_loader:
                feats  = feats.to(device)
                if is_longer is not None:
                    is_longer = is_longer.to(device)
                with autocast():
                    logits = model(feats, is_longer)
                all_pred.extend(logits.argmax(dim=1).cpu().tolist())
                all_true.extend(labels.tolist())

        val_acc  = float(np.mean(np.array(all_pred) == np.array(all_true)))
        avg_loss = total_loss / max(n_steps, 1)
        logger.info(f"    Epoch {epoch+1:2d}: loss={avg_loss:.4f} | val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = copy.deepcopy(model.state_dict())
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                logger.info(f"    Early stop at epoch {epoch+1}")
                break

    model.load_state_dict(best_state)
    return model, best_val_acc


# ── Embedding extraction ───────────────────────────────────────────────────────

def _extract_ft_embeddings(model, X_48k, processor, device, batch_size=16):
    """Extract 512-d embeddings from fine-tuned ClapForMER (no head)."""
    model.eval()
    embs = []
    for start in range(0, len(X_48k), batch_size):
        batch_wavs = [X_48k[i].astype(np.float32) for i in range(start, min(start + batch_size, len(X_48k)))]
        inputs = processor(
            audio=batch_wavs,
            sampling_rate=CLAP_SR,
            return_tensors="pt",
            padding=True,
        )
        feats     = inputs["input_features"].to(device)
        is_longer = inputs.get("is_longer")
        if is_longer is not None:
            is_longer = is_longer.to(device)
        with torch.no_grad(), autocast():
            e = model.get_embeddings(feats, is_longer)  # (B, 512)
        embs.append(e.cpu().float().numpy())
    return np.concatenate(embs, axis=0)


# ── Fold metrics ──────────────────────────────────────────────────────────────

def _fold_metrics(y_true, y_pred):
    fm = compute_all_metrics(np.array(y_true), np.array(y_pred))
    rd = classification_report(
        y_true, y_pred, output_dict=True,
        labels=[0,1,2,3,4], target_names=CLASS_NAMES, zero_division=0,
    )
    fm["f1_per_class"] = {c: rd[c]["f1-score"] for c in CLASS_NAMES}
    return fm


# ── Main ──────────────────────────────────────────────────────────────────────

def run_e12(audio_dir=AUDIO_DIR, mert_layer=None, n_folds=N_FOLDS, n_repeats=1):
    import librosa
    from transformers import ClapModel, ClapProcessor

    effective_layer = MERT_LAYER if mert_layer is None else mert_layer

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir   = os.path.join(RESULTS_DIR, f"E12_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E12", run_dir)

    logger.info("=" * 65)
    logger.info("E12: CLAP LoRA Fine-tuning for MER")
    logger.info(f"CLAP model: {CLAP_MODEL_ID} | LoRA r={LORA_R} α={LORA_ALPHA}")
    if CLAP_SOURCE != CLAP_MODEL_ID:
        logger.info(f"CLAP source: {CLAP_SOURCE} (local)")
    logger.info(f"MERT layer: {effective_layer} | SVM C={SVM_C}")
    logger.info("Models: CLAP_FT_HEAD | CLAP_FT_SVM | CLAP_FT_MERT_SVM")
    logger.info("=" * 65)

    # ── 0. Load & preprocess ─────────────────────────────────────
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

    X_audio  = np.array(X_audio, dtype=np.float32)
    y_labels = np.array(y_labels)
    if y_labels.min() == 1:
        y_labels -= 1

    n = len(y_labels)
    dist = dict(sorted(Counter(y_labels.tolist()).items()))
    logger.info(f"Dataset: {n} samples | dist={dist}")

    # ── 1. Resample to 48kHz for CLAP ────────────────────────────
    logger.info("Resampling to 48kHz for CLAP...")
    X_48k = []
    for i, wav in enumerate(X_audio):
        X_48k.append(librosa.resample(wav, orig_sr=SAMPLE_RATE, target_sr=CLAP_SR))
        if (i + 1) % 100 == 0:
            logger.info(f"  Resampled {i+1}/{n}")

    # ── 2. Frozen MERT embeddings (1024-d) ───────────────────────
    logger.info("\nExtracting frozen MERT embeddings...")
    t0 = time.time()
    X_mert = extract_mert_batch(
        X_audio, sr=SAMPLE_RATE, layer=effective_layer,
        batch_size=MERT_BATCH_SIZE,
    )
    logger.info(f"MERT done: {X_mert.shape} in {(time.time()-t0)/60:.1f} min")
    release_mert()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Load CLAP processor once (shared across folds)
    logger.info(f"\nLoading ClapProcessor from {CLAP_SOURCE}...")
    processor = ClapProcessor.from_pretrained(
        CLAP_SOURCE, local_files_only=os.path.isdir(CLAP_SOURCE)
    )

    # ── 3. 5-fold CV ─────────────────────────────────────────────
    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    folds = list(skf.split(X_mert, y_labels))

    fold_results = {m: [] for m in MODEL_NAMES}
    y_true_all   = {m: [] for m in MODEL_NAMES}
    y_pred_all   = {m: [] for m in MODEL_NAMES}

    t_total = time.time()
    for fold, (train_idx, val_idx) in enumerate(folds):
        logger.info(f"\n{'='*60}\nFOLD {fold+1}/{n_total_folds}\n{'='*60}")

        y_tr = y_labels[train_idx]
        y_va = y_labels[val_idx]
        # seed per fold + validation split INSIDE the training portion:
        # fine-tuning on fit_idx, epoch selection (val accuracy) on iv_idx; the test fold
        # val_idx is used only for scoring. The SVMs that follow are still fitted on the whole train_idx.
        set_global_seed(RANDOM_SEED + fold)
        fit_idx, iv_idx = inner_val_split(train_idx, y_labels, fold)

        # ── 3a. Load fresh ClapModel + apply LoRA ────────────────
        logger.info("  Loading CLAP model...")
        t_load = time.time()
        clap_raw = ClapModel.from_pretrained(
            CLAP_SOURCE, local_files_only=os.path.isdir(CLAP_SOURCE)
        )
        # Freeze text_model entirely (not needed for audio MER)
        for p in clap_raw.text_model.parameters():
            p.requires_grad = False

        # Apply LoRA to audio encoder
        clap_raw.audio_model, n_lora = _apply_lora_to_audio(
            clap_raw.audio_model, LORA_TARGETS, LORA_R, LORA_ALPHA, LORA_DROPOUT
        )
        model = ClapForMER(clap_raw, num_classes=NUM_CLASSES).to(device)

        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total     = sum(p.numel() for p in model.parameters())
        logger.info(
            f"  Model ready in {time.time()-t_load:.1f}s | "
            f"Trainable: {n_trainable:,}/{n_total:,} ({100*n_trainable/n_total:.2f}%)"
        )

        # ── 3b. DataLoaders ───────────────────────────────────────
        collate = _make_collate(processor)
        tr_data = ClapDataset([X_48k[i] for i in fit_idx], y_labels[fit_idx])
        iv_data = ClapDataset([X_48k[i] for i in iv_idx],  y_labels[iv_idx])
        va_data = ClapDataset([X_48k[i] for i in val_idx],   y_va)
        _g = torch.Generator()
        _g.manual_seed(RANDOM_SEED + fold)
        tr_loader = DataLoader(tr_data, batch_size=BATCH_SIZE, shuffle=True,
                               collate_fn=collate, num_workers=0, pin_memory=True,
                               generator=_g)
        iv_loader = DataLoader(iv_data, batch_size=BATCH_SIZE, shuffle=False,
                               collate_fn=collate, num_workers=0, pin_memory=True)
        va_loader = DataLoader(va_data, batch_size=BATCH_SIZE, shuffle=False,
                               collate_fn=collate, num_workers=0, pin_memory=True)

        # ── 3c. Fine-tune ─────────────────────────────────────────
        logger.info(f"  Fine-tuning {MAX_EPOCHS} epochs (batch={BATCH_SIZE})...")
        t_ft = time.time()
        model, best_acc = _train_fold(model, tr_loader, iv_loader, device, y_labels[fit_idx])
        logger.info(f"  Fine-tune done in {(time.time()-t_ft)/60:.1f} min | best_val_acc={best_acc:.4f}")

        # ── 3d. CLAP_FT_HEAD: collect head predictions from val ──
        model.eval()
        head_preds = []
        with torch.no_grad():
            for feats, is_longer, _ in va_loader:
                feats = feats.to(device)
                if is_longer is not None:
                    is_longer = is_longer.to(device)
                with autocast():
                    logits = model(feats, is_longer)
                head_preds.extend(logits.argmax(dim=1).cpu().tolist())

        fm = _fold_metrics(y_va, head_preds)
        fold_results["CLAP_FT_HEAD"].append(fm)
        y_true_all["CLAP_FT_HEAD"].extend(y_va.tolist())
        y_pred_all["CLAP_FT_HEAD"].extend(head_preds)
        logger.info(f"  CLAP_FT_HEAD: Acc={fm['accuracy']:.4f} | F1w={fm['f1_weighted']:.4f}")

        # ── 3e. Extract fine-tuned CLAP embeddings ────────────────
        logger.info("  Extracting fine-tuned CLAP embeddings...")
        X_clap_tr = _extract_ft_embeddings(model, [X_48k[i] for i in train_idx], processor, device)
        X_clap_va = _extract_ft_embeddings(model, [X_48k[i] for i in val_idx],   processor, device)
        logger.info(f"  CLAP_FT emb: train={X_clap_tr.shape} | val={X_clap_va.shape}")

        # Free GPU before SVM
        model.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ── 3f. CLAP_FT_SVM ──────────────────────────────────────
        scaler_clap = StandardScaler()
        Xtr_clap    = scaler_clap.fit_transform(X_clap_tr)
        Xva_clap    = scaler_clap.transform(X_clap_va)
        svm_clap    = SVC(kernel="rbf", C=SVM_C, gamma="scale",
                          class_weight="balanced", probability=False,
                          random_state=RANDOM_SEED)
        svm_clap.fit(Xtr_clap, y_tr)
        pred_svm_clap = svm_clap.predict(Xva_clap)
        fm = _fold_metrics(y_va, pred_svm_clap)
        fold_results["CLAP_FT_SVM"].append(fm)
        y_true_all["CLAP_FT_SVM"].extend(y_va.tolist())
        y_pred_all["CLAP_FT_SVM"].extend(pred_svm_clap.tolist())
        logger.info(f"  CLAP_FT_SVM: Acc={fm['accuracy']:.4f} | F1w={fm['f1_weighted']:.4f}")

        # ── 3g. CLAP_FT_MERT_SVM ─────────────────────────────────
        X_concat_tr = np.concatenate([X_clap_tr, X_mert[train_idx]], axis=1)
        X_concat_va = np.concatenate([X_clap_va, X_mert[val_idx]],   axis=1)
        scaler_cat  = StandardScaler()
        Xtr_cat     = scaler_cat.fit_transform(X_concat_tr)
        Xva_cat     = scaler_cat.transform(X_concat_va)
        svm_cat     = SVC(kernel="rbf", C=SVM_C, gamma="scale",
                          class_weight="balanced", probability=False,
                          random_state=RANDOM_SEED)
        svm_cat.fit(Xtr_cat, y_tr)
        pred_cat = svm_cat.predict(Xva_cat)
        fm = _fold_metrics(y_va, pred_cat)
        fold_results["CLAP_FT_MERT_SVM"].append(fm)
        y_true_all["CLAP_FT_MERT_SVM"].extend(y_va.tolist())
        y_pred_all["CLAP_FT_MERT_SVM"].extend(pred_cat.tolist())
        logger.info(f"  CLAP_FT_MERT_SVM: Acc={fm['accuracy']:.4f} | F1w={fm['f1_weighted']:.4f}")

        # Clean up
        del model, clap_raw, svm_clap, svm_cat, X_clap_tr, X_clap_va

    elapsed = time.time() - t_total

    # ── 4. Aggregate & report ─────────────────────────────────────
    all_results = {}
    conditions  = {
        "CLAP_FT_HEAD":     "clap_ft_head",
        "CLAP_FT_SVM":      "clap_ft_svm",
        "CLAP_FT_MERT_SVM": "clap_ft_mert_svm",
    }
    logger.info("\n" + "=" * 65)
    logger.info("FINAL RESULTS")
    logger.info("=" * 65)

    for m in MODEL_NAMES:
        mm = aggregate_fold_results(fold_results[m])
        all_results[m] = build_result_entry(
            m, conditions[m], fold_results[m], mm,
            y_true_all[m], y_pred_all[m], [], elapsed,
        )
        save_partial_results(all_results, "E12", timestamp, results_dir=run_dir)
        logger.info(
            f"{m:<22} Acc={mm['accuracy_mean']:.4f}±{mm['accuracy_std']:.4f} "
            f"| F1w={mm['f1_weighted_mean']:.4f}"
        )
        visualize_after_training([], y_true_all[m], y_pred_all[m], m)

    visualize_comparison(all_results, MODEL_NAMES)

    dataset_stats = {
        "total_samples": n,
        "class_distribution": {str(k): v for k, v in dist.items()},
        "clap_model": CLAP_MODEL_ID,
        "clap_source": CLAP_SOURCE,
        "mert_layer": str(effective_layer),
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_targets": LORA_TARGETS,
        "max_epochs": MAX_EPOCHS,
        "batch_size": BATCH_SIZE,
        "svm_c": SVM_C,
    }
    serialize_and_save_results(
        all_results=all_results,
        approach_name="E12",
        timestamp=timestamp,
        extra_data={"dataset_stats": dataset_stats, "config": get_config_snapshot("E12", n_folds=n_folds, n_repeats=n_repeats)},
        results_dir=run_dir,
    )
    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E12: CLAP LoRA Fine-tuning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--audio_dir",  default=AUDIO_DIR)
    parser.add_argument("--mert_layer", default=None)
    add_cv_args(parser)
    args = parser.parse_args()
    run_e12(audio_dir=args.audio_dir, mert_layer=args.mert_layer, n_folds=args.n_folds, n_repeats=args.n_repeats)
