"""
CLAP Feature Extraction Module (E11).
Extracts 512-d audio embeddings from a pretrained CLAP model.

Pipeline:
  Audio → resample 48 kHz → CLAP audio encoder → L2-norm projected embedding
  → 512-d embedding per clip

CLAP (Contrastive Language-Audio Pretraining) learns a joint representation of audio and text,
including emotion descriptions — unlike MERT (music understanding), CLAP encodes
semantic concepts such as "happy", "sad", "energetic" directly.

Ref: Wu et al. (2023) "Large-Scale Contrastive Language-Audio Pretraining with
     Feature Fusion and Keyword-to-Caption Augmentation." ICASSP 2023.
     https://huggingface.co/laion/larger_clap_general
"""

import numpy as np
import logging
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import CLAP_MODEL_ID, CLAP_SOURCE

logger = logging.getLogger(__name__)

_clap_model = None
_clap_processor = None
# base seed for the random preprocessing step of ClapFeatureExtractor
from configs.config import RANDOM_SEED as CLAP_SEED
_clap_loaded_name = None


def _clip_seed(wav):
    """Deterministic seed of a clip, derived from the waveform content (CRC32 of the float32 bytes)."""
    import zlib
    return (CLAP_SEED + zlib.crc32(np.ascontiguousarray(wav, dtype=np.float32).tobytes())) % (2 ** 32)

CLAP_SR = 48000
CLAP_DIM = 512

CLAP_PRIMARY  = CLAP_SOURCE

# Zero-shot prompts per class: (Dynamic, Happy, Sad, Relaxing, Anxious)
CLAP_CLASS_PROMPTS = [
    ["dynamic energetic powerful driving music",
     "fast tempo energetic rhythmic music with strong beat"],
    ["happy cheerful joyful upbeat music",
     "positive uplifting playful bright music"],
    ["sad melancholic sorrowful emotional music",
     "slow mournful tender touching music"],
    ["relaxing calm peaceful soothing music",
     "gentle ambient tranquil soft background music"],
    ["anxious tense nervous suspenseful music",
     "dark dramatic unsettling restless music"],
]


def _get_clap(model_name=None):
    global _clap_model, _clap_processor, _clap_loaded_name

    if model_name is None:
        model_name = CLAP_PRIMARY

    if _clap_model is not None and _clap_loaded_name == model_name:
        return _clap_model, _clap_processor

    import torch
    from transformers import ClapModel, ClapProcessor

    is_local = os.path.isdir(model_name)
    # No fallback model: if this model cannot be loaded the run stops, so that a re-run never
    # silently uses another CLAP checkpoint.
    candidates = [(model_name, is_local)]

    for name, local in candidates:
        try:
            logger.info(f"Loading CLAP: {name} {'(local)' if local else '(HuggingFace)'} ...")
            _clap_processor = ClapProcessor.from_pretrained(name, local_files_only=local)
            _clap_model = ClapModel.from_pretrained(name, local_files_only=local)
            _clap_loaded_name = name
            break
        except Exception as e:
            logger.warning(f"Failed to load {name}: {e}")
            _clap_model = None
            _clap_processor = None

    if _clap_model is None:
        raise RuntimeError(f"Cannot load the CLAP model {model_name}; no fallback model is used")

    _clap_model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _clap_model = _clap_model.to(device)

    total = sum(p.numel() for p in _clap_model.parameters())
    logger.info(f"CLAP loaded: {_clap_loaded_name} | {total/1e6:.1f}M params on {device}")
    return _clap_model, _clap_processor


def extract_clap_batch(X_audio, sr=22050, batch_size=16, model_name=CLAP_PRIMARY):
    """
    Extracts CLAP audio embeddings for the whole batch.

    Args:
        X_audio:    (n_samples, T) float32 array or list of 1-D arrays
        sr:         sample rate of X_audio (resampled to CLAP_SR=48kHz if different)
        batch_size: number of clips per GPU batch
        model_name: CLAP model ID on HuggingFace

    Returns:
        embeddings (n_samples, 512) float32, L2-normalized
    """
    import torch
    import librosa

    model, processor = _get_clap(model_name)
    device = next(model.parameters()).device
    n = len(X_audio)
    embeddings = np.zeros((n, CLAP_DIM), dtype=np.float32)

    need_resample = (sr != CLAP_SR)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch, seeds = [], []
        for i in range(start, end):
            wav = X_audio[i].astype(np.float32)
            seeds.append(_clip_seed(wav))  # seed from the clip content, before resampling
            if need_resample:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=CLAP_SR)
            batch.append(wav)

        # ClapFeatureExtractor (truncation="fusion") picks mel chunks at random with
        # np.random for audio longer than 10 s, so without a seed the embedding changes between two
        # runs. EACH clip is preprocessed with a seed derived from the CONTENT of its
        # waveform (_clip_seed) ⇒ the same clip gives the same embedding whatever the batch size,
        # its position in the list or the population (903 / 857 / 732). The global np.random
        # state is restored after each batch so that later random steps are not disturbed.
        feats, longer = [], []
        _rng_state = np.random.get_state()
        for j, wav in enumerate(batch):
            np.random.seed(seeds[j])
            one = processor(
                audio=[wav],
                sampling_rate=CLAP_SR,
                return_tensors="pt",
                padding=True,
            )
            feats.append(one["input_features"])
            if one.get("is_longer") is not None:
                longer.append(one["is_longer"])
        np.random.set_state(_rng_state)
        inputs = {"input_features": torch.cat(feats, dim=0)}
        if longer:
            inputs["is_longer"] = torch.cat(longer, dim=0)
        inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}

        with torch.no_grad():
            audio_out = model.audio_model(
                input_features=inputs["input_features"],
                is_longer=inputs.get("is_longer"),
            )
            audio_emb = model.audio_projection(audio_out.pooler_output)  # (B, 512)

        embeddings[start:end] = audio_emb.cpu().float().numpy()

        if end % 100 == 0 or end == n:
            logger.info(f"CLAP extracted: {end}/{n}")

    return embeddings


def get_clap_text_embeddings(model_name=CLAP_PRIMARY):
    """
    Computes text embeddings for the 5 MER clusters, used for zero-shot classification.
    Each cluster uses several prompts → average → renormalize.

    Returns:
        text_embeddings (5, 512) float32, L2-normalized
    """
    import torch

    model, processor = _get_clap(model_name)
    device = next(model.parameters()).device

    class_embeds = []
    for prompts in CLAP_CLASS_PROMPTS:
        inputs = processor(text=prompts, return_tensors="pt", padding=True)
        input_ids      = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        with torch.no_grad():
            text_out = model.text_model(input_ids=input_ids, attention_mask=attention_mask)
            text_emb = model.text_projection(text_out.pooler_output)  # (n_prompts, 512)
        avg = text_emb.mean(dim=0).cpu().float().numpy()
        class_embeds.append(avg)

    text_emb = np.stack(class_embeds, axis=0)  # (5, 512)
    norms = np.linalg.norm(text_emb, axis=1, keepdims=True)
    return text_emb / (norms + 1e-8)


def release_clap():
    global _clap_model, _clap_processor, _clap_loaded_name
    import torch
    if _clap_model is not None:
        _clap_model.cpu()
        del _clap_model
        _clap_model = None
    _clap_processor = None
    _clap_loaded_name = None
    torch.cuda.empty_cache()
    logger.info("CLAP model released from GPU/RAM.")
