"""
E13 Runner: MERT fine-tuning with LoRA (Low-Rank Adaptation).

Ablation against E9 (frozen MERT):
  ✓ LoRA adapters on the attention Q,V layers — ~2M additional trainable parameters
  ✓ Differential LR: LoRA params LR=1e-4, head LR=1e-3
  ✓ Mixed precision (fp16) + gradient checkpointing → keeps VRAM at ~5-6GB
  ✗ Backbone architecture unchanged: MERT-v1-330M

Fallback: if peft is not available → unfreeze the last transformer layers.

LoRA:
  - rank r=8, alpha=16 → ~2M extra trainable params
  - target: query + value projection in the 24 attention layers
  - dropout=0.1

Ref: Hu et al. (2022) "LoRA: Low-Rank Adaptation of Large Language Models."
     https://arxiv.org/abs/2106.09685

Usage:
    python e13_mert_lora.py --data_dir /path/to/mirex/audio
"""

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
    RESULTS_DIR, CHECKPOINT_DIR, EARLY_STOPPING_PATIENCE,
    MERT_MODEL_ID, MERT_SAMPLE_RATE,
    MERT_EMBEDDING_DIM, MERT_BATCH_SIZE,
)
from utils.data_loader import load_audio_dataset, setup_approach_logging, teardown_approach_logging
from utils.result_utils import (
    aggregate_fold_results, build_result_entry,
    serialize_and_save_results, visualize_after_training, visualize_comparison,
)
from preprocessing.audio_preprocessing import preprocess_single_audio, filter_dataset_by_quality
from evaluation.metrics import compute_all_metrics
from evaluation.visualization import set_run_dir
from sklearn.metrics import classification_report
from utils.cv_utils import make_cv, add_cv_args
from utils.repro import set_global_seed, inner_val_split
from utils.fold_cache import FoldCache

logger = logging.getLogger(__name__)

# ── Hyperparams LoRA ──────────────────────────────────────────
LORA_R          = 8
LORA_ALPHA      = 16
LORA_DROPOUT    = 0.1
LORA_TARGETS    = ["q_proj", "v_proj"]   # MERT attention projection names
LR_LORA         = 1e-4    # LoRA + backbone params
LR_HEAD         = 1e-3    # classification head
WEIGHT_DECAY    = 1e-2
WARMUP_RATIO    = 0.1     # 10% epochs for warmup
EPOCHS_FINETUNE = 30      # few epochs because fine-tuning overfits easily
BATCH_SIZE_FT   = 4       # small, to fit the VRAM with gradients
GRAD_ACCUM      = 4       # effective batch = 4 × 4 = 16
UNFREEZE_LAYERS = 1       # last fallback: unfreeze only 1 layer (50M → 12.5M params)


def _load_mert_base():
    """Loads the MERT model + processor. Returns (model, processor, device)."""
    import torch
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(MERT_MODEL_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(MERT_MODEL_ID, trust_remote_code=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    return model, processor, device


def _apply_lora_manual(model, target_names, r, alpha, dropout_p):
    """
    LoRA without peft: wraps the target nn.Linear layers with a rank-r adapter.
    Freezes the whole backbone first; only lora_A and lora_B require grad.
    Ref: Hu et al. (2022) LoRA, Eq. 1-4.
    """
    import math
    import torch
    import torch.nn as nn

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

    for p in model.parameters():
        p.requires_grad = False

    n_replaced = 0
    for full_name, module in list(model.named_modules()):
        child_name = full_name.rsplit(".", 1)[-1] if "." in full_name else full_name
        if isinstance(module, nn.Linear) and child_name in target_names:
            parts = full_name.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], _LoRALinear(module, r, alpha, dropout_p))
            n_replaced += 1

    if n_replaced == 0:
        # Log the available linear names for debugging
        linear_names = sorted({
            full_name.rsplit(".", 1)[-1] if "." in full_name else full_name
            for full_name, m in model.named_modules()
            if isinstance(m, nn.Linear)
        })
        raise ValueError(
            f"No linear layers found with names {target_names}. "
            f"Linear layer names in the model: {linear_names[:20]}"
        )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Manual LoRA: {n_replaced} layers replaced, "
        f"{trainable:,} trainable / {total:,} total ({100*trainable/total:.2f}%)"
    )
    return model


def _apply_lora(model):
    """
    Freezes the whole backbone and adds LoRA adapters.
    Order of preference: peft → manual LoRA → unfreeze 1 layer.
    Returns (model, method_name).
    """
    # Freeze everything before any attempt
    for p in model.parameters():
        p.requires_grad = False

    # 1. peft LoRA
    try:
        from peft import LoraConfig, get_peft_model
        lora_cfg = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            target_modules=LORA_TARGETS,
            lora_dropout=LORA_DROPOUT,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        trainable, total = model.get_nb_trainable_parameters()
        logger.info(
            f"peft LoRA: {trainable:,} trainable / {total:,} total "
            f"({100*trainable/total:.2f}%)"
        )
        return model, "peft_lora"
    except Exception as e:
        logger.warning(f"peft not available ({e}) — trying manual LoRA")

    # 2. Manual LoRA (needs neither peft nor torchao)
    try:
        model = _apply_lora_manual(model, LORA_TARGETS, LORA_R, LORA_ALPHA, LORA_DROPOUT)
        return model, "manual_lora"
    except Exception as e2:
        logger.warning(f"Manual LoRA failed ({e2}) — fallback: unfreeze {UNFREEZE_LAYERS} layer(s)")
        return _unfreeze_last_layers(model), "unfreeze"


def _unfreeze_last_layers(model):
    """Fallback: freeze everything, then unfreeze the last N layers."""
    for p in model.parameters():
        p.requires_grad = False

    # MERT is based on HuBERT → encoder.layers
    encoder_layers = None
    if hasattr(model, "encoder") and hasattr(model.encoder, "layers"):
        encoder_layers = model.encoder.layers
    elif hasattr(model, "hubert") and hasattr(model.hubert, "encoder"):
        encoder_layers = model.hubert.encoder.layers

    if encoder_layers is not None:
        for layer in encoder_layers[-UNFREEZE_LAYERS:]:
            for p in layer.parameters():
                p.requires_grad = True
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Unfreeze {UNFREEZE_LAYERS} layers: {trainable:,} trainable params")
    else:
        logger.warning("encoder.layers not found — unfreezing the whole model (slow)")
        for p in model.parameters():
            p.requires_grad = True

    return model


def _build_head(embedding_dim: int, num_classes: int):
    """MLP classification head (PyTorch)."""
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(embedding_dim, 256),
        nn.GELU(),
        nn.LayerNorm(256),   # LayerNorm instead of BN: does not crash with batch_size=1
        nn.Dropout(0.4),
        nn.Linear(256, 128),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(128, num_classes),
    )


def _audio_to_embedding(model, processor, audio_batch, device, use_fp16):
    """
    Turns a batch of waveforms into MERT embeddings (mean pooling of the last layer).
    audio_batch: list of np.ndarray (22050 Hz)
    Returns: Tensor (batch, 768)
    """
    import torch
    import librosa

    # Resample to 24kHz
    resampled = [
        librosa.resample(a.astype(np.float32), orig_sr=SAMPLE_RATE, target_sr=MERT_SAMPLE_RATE)
        for a in audio_batch
    ]

    inputs = processor(
        resampled,
        sampling_rate=MERT_SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    dtype = torch.float16 if use_fp16 else torch.float32
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_fp16):
        outputs = model(**inputs)

    # Mean pooling of the last hidden state. last_hidden_state equals hidden_states[-1]
    # of transformers 4.x; used because from 5.x MERTModel returns hidden_states=None.
    emb = outputs.last_hidden_state.mean(dim=1)  # (batch, hidden_size)
    return emb.float()


def _train_one_fold(
    mert_model, head, processor, device,
    X_tr, y_tr, X_va, y_va,
    class_weights_tensor,
    use_fp16,
    X_te=None,
):
    """
    Train 1 fold: fine-tune MERT (LoRA/partial) + head.

    (X_va, y_va) is the INNER VALIDATION split of the training portion: used for early stopping.
    X_te is the test fold: predicted only once, with the best weights.
    Returns: (y_pred_te, history_dict)
    """
    import torch
    import torch.nn as nn
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR

    n_tr = len(X_tr)
    n_va = len(X_va)
    total_steps = (n_tr // BATCH_SIZE_FT + 1) * EPOCHS_FINETUNE
    warmup_steps = int(total_steps * WARMUP_RATIO)

    # Differential LR: LoRA/backbone params vs head params
    lora_params = [p for n, p in mert_model.named_parameters() if p.requires_grad]
    head_params = list(head.parameters())

    optimizer = AdamW([
        {"params": lora_params, "lr": LR_LORA, "weight_decay": WEIGHT_DECAY},
        {"params": head_params,  "lr": LR_HEAD,  "weight_decay": 1e-4},
    ])
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS_FINETUNE, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16 and device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss(weight=class_weights_tensor.to(device))

    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    best_val_loss = float("inf")
    best_head_state = None
    best_mert_trainable = None   # ES must restore the trainable MERT parameters too, not only the head
    patience_count = 0

    # Shuffle indices (fixed seed; torch is already seeded per fold in the outer loop)
    rng = np.random.default_rng(RANDOM_SEED)

    for epoch in range(EPOCHS_FINETUNE):
        # ── Train ────────────────────────────────────────────
        mert_model.train()
        head.train()
        epoch_loss, epoch_correct = 0.0, 0
        idx = rng.permutation(n_tr)
        optimizer.zero_grad()

        for step, start in enumerate(range(0, n_tr, BATCH_SIZE_FT)):
            batch_idx = idx[start:start + BATCH_SIZE_FT]
            audio_batch = [X_tr[i] for i in batch_idx]
            labels = torch.tensor(y_tr[batch_idx], dtype=torch.long, device=device)

            emb = _audio_to_embedding(mert_model, processor, audio_batch, device, use_fp16)
            logits = head(emb)
            loss = loss_fn(logits, labels) / GRAD_ACCUM

            scaler.scale(loss).backward()

            if (step + 1) % GRAD_ACCUM == 0 or start + BATCH_SIZE_FT >= n_tr:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    lora_params + head_params, max_norm=1.0
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            epoch_loss += loss.item() * GRAD_ACCUM * len(batch_idx)
            epoch_correct += (logits.argmax(dim=1) == labels).sum().item()

        scheduler.step()
        train_loss = epoch_loss / n_tr
        train_acc = epoch_correct / n_tr

        # ── Validation ───────────────────────────────────────
        mert_model.eval()
        head.eval()
        val_loss, val_correct = 0.0, 0
        all_preds = []

        with torch.no_grad():
            for start in range(0, n_va, BATCH_SIZE_FT):
                audio_batch = [X_va[i] for i in range(start, min(start + BATCH_SIZE_FT, n_va))]
                labels = torch.tensor(
                    y_va[start:start + BATCH_SIZE_FT], dtype=torch.long, device=device
                )
                emb = _audio_to_embedding(mert_model, processor, audio_batch, device, use_fp16)
                logits = head(emb)
                val_loss += loss_fn(logits, labels).item() * len(audio_batch)
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                all_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())

        val_loss /= n_va
        val_acc = val_correct / n_va

        history["loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)

        if (epoch + 1) % 5 == 0:
            logger.info(
                f"  Epoch {epoch+1}/{EPOCHS_FINETUNE}: "
                f"loss={train_loss:.4f}, acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
            )

        # Early stopping on val_loss
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_head_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
            best_mert_trainable = {
                k: v.detach().cpu().clone()
                for k, v in mert_model.named_parameters()
                if v.requires_grad
            }
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= EARLY_STOPPING_PATIENCE:
                logger.info(f"  Early stopping at epoch {epoch+1}")
                break

    # Restore best head + MERT trainable params (LoRA weights / unfrozen layers)
    if best_head_state is not None:
        head.load_state_dict(best_head_state)
    if best_mert_trainable is not None:
        with torch.no_grad():
            for name, param in mert_model.named_parameters():
                if name in best_mert_trainable:
                    param.copy_(best_mert_trainable[name])

    # Final predictions with the best weights
    mert_model.eval()
    head.eval()
    final_preds = []
    X_out = X_va if X_te is None else X_te
    n_out = len(X_out)
    with torch.no_grad():
        for start in range(0, n_out, BATCH_SIZE_FT):
            audio_batch = [X_out[i] for i in range(start, min(start + BATCH_SIZE_FT, n_out))]
            emb = _audio_to_embedding(mert_model, processor, audio_batch, device, use_fp16)
            preds = head(emb).argmax(dim=1).cpu().numpy().tolist()
            final_preds.extend(preds)

    return np.array(final_preds), history


def run_e13(audio_dir: str = AUDIO_DIR, n_folds=N_FOLDS, n_repeats=1,
                   fold_cache_dir=None, fold_cache_read=None, max_hours=None):
    """
    MERT + LoRA fine-tuning.

    COST WARNING: n_repeats=1 takes about 9.7 hours for 5 folds (~116 min
    per fold, Kaggle GPU). With n_repeats=5, 25 folds ≈ **48 hours**, which no session can
    hold. Use the fold cache to split it over several sessions, or keep n_repeats=1.

      fold_cache_dir  : where the per-fold results are WRITTEN (default CHECKPOINT_DIR/E13)
      fold_cache_read : READ-ONLY directory with the cache of an earlier session (Kaggle dataset)
      max_hours       : stop deliberately instead of letting the session be cut in the middle of a fold
    """
    """
    E13: MERT fine-tuning with LoRA.
    Ablation against E9 (frozen MERT).
    """
    import torch

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"E13_{timestamp}")
    set_run_dir(run_dir)
    log_handler = setup_approach_logging("E13", run_dir)

    logger.info("=" * 60)
    logger.info("E13: MERT fine-tuning with LoRA")
    logger.info(f"LoRA: r={LORA_R}, alpha={LORA_ALPHA}, targets={LORA_TARGETS}")
    logger.info(f"LR: LoRA={LR_LORA}, head={LR_HEAD}")
    logger.info(f"Epochs: {EPOCHS_FINETUNE}, batch={BATCH_SIZE_FT}×{GRAD_ACCUM} accum")
    logger.info("Ablation vs E9: LoRA fine-tuning vs frozen embeddings")
    logger.info("=" * 60)

    # ── 1. Load audio ─────────────────────────────────────────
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

    X_audio = np.array(X_audio, dtype=np.float32)
    y_labels = np.array(y_labels)
    if y_labels.min() == 1:
        y_labels -= 1

    dataset_stats = {
        "total_samples": len(y_labels),
        "class_distribution": {
            str(k): v for k, v in dict(sorted(Counter(y_labels).items())).items()
        },
    }
    logger.info(f"Dataset: {len(y_labels)} samples, {dataset_stats['class_distribution']}")

    # ── 2. Load MERT + store the base state_dict (avoids deepcopy of 1.3GB × 5 folds) ──
    logger.info(f"\nLoading MERT: {MERT_MODEL_ID}...")
    mert_base, processor, device = _load_mert_base()
    use_fp16 = (device.type == "cuda")

    # Store the CPU state_dict once — reloading is ~10× faster than deepcopy
    base_state = {k: v.cpu().clone() for k, v in mert_base.state_dict().items()}
    actual_dim = mert_base.config.hidden_size
    del mert_base  # frees RAM right after storing the state

    # ── 3. CV Loop ────────────────────────────────────────────
    from sklearn.model_selection import StratifiedKFold
    from sklearn.utils.class_weight import compute_class_weight
    from transformers import AutoModel

    skf, n_total_folds, cv_desc = make_cv(n_folds, n_repeats)
    fold_results = []
    all_y_true, all_y_pred, all_histories = [], [], []
    t_start = time.time()

    cache = FoldCache(
        cache_dir=fold_cache_dir or os.path.join(CHECKPOINT_DIR, "E13"),
        tag="mert_lora",
        signature={
            "approach": "E13",
            "n_folds": n_folds,
            "n_repeats": n_repeats,
            "seed": RANDOM_SEED,
            "n_samples": int(len(y_labels)),
            "epochs_finetune": EPOCHS_FINETUNE,
        },
        read_dirs=fold_cache_read,
    )
    n_done = len(cache.done_folds(n_total_folds))
    logger.info(f"Fold cache: {cache.cache_dir} | {n_done}/{n_total_folds} folds already present")
    if max_hours:
        logger.info(f"Time limit: {max_hours}h — stops deliberately before the session ends")

    stopped_early = False
    fold_minutes = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_audio, y_labels)):
        # seed per fold + validation split INSIDE the training portion
        set_global_seed(RANDOM_SEED + fold)
        fit_idx, iv_idx = inner_val_split(train_idx, y_labels, fold)
        X_tr, y_tr = X_audio[fit_idx], y_labels[fit_idx]
        X_iv, y_iv = X_audio[iv_idx], y_labels[iv_idx]
        X_va, y_va = X_audio[val_idx], y_labels[val_idx]

        # ── Load from the cache if this fold was run in an earlier session ──
        hit = cache.load(fold)
        if hit:
            fold_results.append(hit["metrics"])
            all_y_true.extend(hit["y_true"])
            all_y_pred.extend(hit["y_pred"])
            all_histories.append(hit["history"])
            logger.info(f"--- Fold {fold+1}/{n_total_folds}: skipped (result already present) "
                        f"Acc={hit['metrics']['accuracy']:.4f}")
            continue

        # ── Stop deliberately if there is not enough time for another fold ──
        if max_hours:
            elapsed_h = (time.time() - t_start) / 3600
            need_h = (np.mean(fold_minutes) / 60) if fold_minutes else 0.0
            if elapsed_h + need_h > max_hours:
                logger.warning(
                    f"\nDELIBERATE STOP before fold {fold+1}: ran {elapsed_h:.2f}h, "
                    f"the next fold needs ~{need_h:.2f}h, beyond the limit of {max_hours}h.\n"
                    f"Results of {len(fold_results)}/{n_total_folds} folds are saved in the cache — "
                    f"run again to continue."
                )
                stopped_early = True
                break

        logger.info(f"\n{'='*50}\n--- Fold {fold+1}/{n_total_folds} ---")
        t_fold = time.time()

        # Class weights
        cw = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
        cw_tensor = torch.tensor(cw, dtype=torch.float32)

        # Fresh MERT: load from the cache, then restore the state_dict (~10× faster than deepcopy)
        mert_model = AutoModel.from_pretrained(
            MERT_MODEL_ID, trust_remote_code=True, local_files_only=True
        )
        mert_model.load_state_dict(base_state)
        mert_model, method = _apply_lora(mert_model)
        if fold == 0:
            logger.info(f"Fine-tuning method: {method}")

        # Gradient checkpointing (less VRAM)
        if hasattr(mert_model, "gradient_checkpointing_enable"):
            mert_model.gradient_checkpointing_enable()

        mert_model = mert_model.to(device)
        head = _build_head(actual_dim, NUM_CLASSES).to(device)

        logger.info(f"Training fold {fold+1}...")
        y_pred, history = _train_one_fold(
            mert_model, head, processor, device,
            X_tr, y_tr, X_iv, y_iv,
            cw_tensor, use_fp16,
            X_te=X_va,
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
        logger.info(
            f"Fold {fold+1}: Acc={fm['accuracy']:.4f}, "
            f"F1w={fm['f1_weighted']:.4f}, F1m={fm['f1_macro']:.4f} "
            f"({fold_minutes[-1]:.1f} min)"
        )

        # Save immediately — this fold is not lost even if the session is cut
        cache.save(fold, metrics=fm, y_true=y_va, y_pred=y_pred, history=history)

        # Free VRAM
        del mert_model, head
        torch.cuda.empty_cache()

    # ── 4. Save ───────────────────────────────────────────────
    if not fold_results:
        logger.error("No fold completed — no result written. "
                     "Check whether --max_hours is too small.")
        teardown_approach_logging(log_handler)
        return {}

    training_time_seconds = time.time() - t_start
    mean_metrics = aggregate_fold_results(fold_results)
    all_results = {
        "MERT_LoRA_baseline": build_result_entry(
            "MERT_LoRA", "baseline",
            fold_results, mean_metrics,
            all_y_true, all_y_pred,
            all_histories, training_time_seconds,
        )
    }

    complete = len(fold_results) == n_total_folds
    logger.info(
        f"\nMERT LoRA ({len(fold_results)}/{n_total_folds} fold"
        f"{'' if complete else ' — INCOMPLETE'}): "
        f"Acc={mean_metrics['accuracy_mean']:.4f}±{mean_metrics['accuracy_std']:.4f}, "
        f"F1w={mean_metrics['f1_weighted_mean']:.4f}±{mean_metrics['f1_weighted_std']:.4f}"
    )
    if not complete:
        logger.warning(
            f"INCOMPLETE RESULTS — {n_total_folds - len(fold_results)} folds left.\n"
            f"  Save Version, upload {cache.cache_dir} as a dataset, then run again with\n"
            f"  --fold_cache_read <dataset_path> to continue."
        )
    dataset_stats["folds_completed"] = len(fold_results)
    dataset_stats["folds_expected"] = n_total_folds
    dataset_stats["is_complete"] = complete
    dataset_stats["stopped_early"] = stopped_early
    dataset_stats["fold_cache_dir"] = cache.cache_dir

    visualize_after_training(all_histories, all_y_true, all_y_pred, "MERT_LoRA_baseline")
    visualize_comparison(all_results, ["MERT_LoRA"])

    serialize_and_save_results(
        all_results=all_results,
        approach_name="E13",
        timestamp=timestamp,
        extra_data={
            "dataset_stats": dataset_stats,
            "finetune_method": "lora",
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "config": get_config_snapshot("E13", n_folds=n_folds, n_repeats=n_repeats),
        },
        results_dir=run_dir,
    )

    teardown_approach_logging(log_handler)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E13: MERT LoRA Fine-tuning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
COST: ~116 min/fold. n_repeats=1 → 9.7h (just fits 1 session).
         n_repeats=5 → 25 folds ≈ 48 HOURS, must be split over ~5 sessions:

  python e13_mert_lora.py --n_repeats 5 --max_hours 10
  python e13_mert_lora.py --n_repeats 5 --max_hours 10 \\
      --fold_cache_read /kaggle/input/e13-fold-cache
        """,
    )
    parser.add_argument("--data_dir", type=str, default=AUDIO_DIR)
    parser.add_argument("--fold_cache_dir", default=None,
                        help="where the per-fold cache is written (default CHECKPOINT_DIR/E13)")
    parser.add_argument("--fold_cache_read", nargs="*", default=None,
                        help="read-only directory with the cache of an earlier session")
    parser.add_argument("--max_hours", type=float, default=None,
                        help="stop deliberately after this many hours, instead of being cut in the middle of a fold")
    add_cv_args(parser)
    args = parser.parse_args()
    run_e13(
        args.data_dir, n_folds=args.n_folds, n_repeats=args.n_repeats,
        fold_cache_dir=args.fold_cache_dir, fold_cache_read=args.fold_cache_read,
        max_hours=args.max_hours,
    )
