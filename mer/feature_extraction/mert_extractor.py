"""
MERT Feature Extraction Module (E9).
Extracts 1024-d embeddings from the pretrained MERT-v1-330M.
(MERT-v1-330M has hidden_size = 1024. The actual dimension is always read from model.config.hidden_size.)

Pipeline:
  Audio → resample 24 kHz → MERT transformer → mean pool over time
  → 1024-d embedding per clip

Ref: Li et al. (2023) "MERT: Acoustic Music Understanding Model
     with Large-Scale Self-supervised Training." ICLR 2024.
     https://huggingface.co/m-a-p/MERT-v1-330M
"""

import numpy as np
import logging
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    MERT_MODEL_ID,
    MERT_SOURCE,
    MERT_SAMPLE_RATE,
    MERT_EMBEDDING_DIM,
    MERT_LAYER,
    MERT_BATCH_SIZE,
    SAMPLE_RATE,
)

logger = logging.getLogger(__name__)

_mert_model = None
_mert_processor = None


def _get_mert():
    """Loads the MERT model and processor (lazy, cached)."""
    global _mert_model, _mert_processor
    if _mert_model is not None:
        return _mert_model, _mert_processor

    import torch
    from transformers import AutoModel, AutoProcessor

    local = MERT_SOURCE != MERT_MODEL_ID
    logger.info(f"Loading MERT: {MERT_SOURCE} {'(local)' if local else '(HuggingFace)'} ...")
    kwargs = {"trust_remote_code": True, "local_files_only": local}
    if local:
        # Disables the update check of custom code when loading locally — avoids HF network requests
        kwargs["code_revision"] = None
    _mert_processor = AutoProcessor.from_pretrained(MERT_SOURCE, **kwargs)
    _mert_model = AutoModel.from_pretrained(MERT_SOURCE, **kwargs)
    _mert_model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _mert_model = _mert_model.to(device)
    logger.info(f"MERT loaded on {device}")

    return _mert_model, _mert_processor


def _extract_embedding(audio_22k: np.ndarray, layer: int = MERT_LAYER) -> np.ndarray:
    """
    Extracts the MERT embedding of 1 audio clip.

    Args:
        audio_22k: waveform 1-D float32, sample rate 22050 Hz
        layer: transformer layer of the embedding (-1 = last, "all" = mean of all 25)

    Returns:
        embedding (1024,) float32
    """
    import torch
    import librosa

    model, processor = _get_mert()
    device = next(model.parameters()).device

    # Resample 22050 → 24000 Hz
    if SAMPLE_RATE != MERT_SAMPLE_RATE:
        audio_24k = librosa.resample(
            audio_22k, orig_sr=SAMPLE_RATE, target_sr=MERT_SAMPLE_RATE
        )
    else:
        audio_24k = audio_22k

    inputs = processor(
        audio_24k,
        sampling_rate=MERT_SAMPLE_RATE,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        _, hidden_states = mert_forward_hidden_states(model, inputs)

    # hidden_states: tuple of (1, T, 1024) × 25 layers

    if layer == "all":
        # Mean over all 25 layers, then mean-pool over time
        stacked = torch.stack(hidden_states, dim=0)       # (25, 1, T, 1024)
        emb = stacked.mean(dim=0).squeeze(0).mean(dim=0)  # (1024,)
    else:
        # Single layer (default: last = -1)
        emb = hidden_states[layer].squeeze(0).mean(dim=0)  # (1024,)

    return emb.cpu().float().numpy()


def extract_mert_batch(
    X_audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    layer=MERT_LAYER,
    batch_size: int = MERT_BATCH_SIZE,
) -> np.ndarray:
    """
    Extracts MERT embeddings for the whole audio batch.

    Args:
        X_audio:    (n_samples, target_length) float32 array
        sr:         sample rate of X_audio
        layer:      transformer layer (-1 = last, "all" = mean of all)
        batch_size: number of clips processed per log step (not the GPU batch)

    Returns:
        embeddings (n_samples, hidden_size) float32
    """
    import torch
    import librosa

    model, processor = _get_mert()
    device = next(model.parameters()).device
    n = len(X_audio)
    # Actual embedding dim from the model config (no hard-coded value)
    actual_dim = model.config.hidden_size
    embeddings = np.zeros((n, actual_dim), dtype=np.float32)

    # Resample everything once if needed
    need_resample = (sr != MERT_SAMPLE_RATE)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_audio = []
        for i in range(start, end):
            audio = X_audio[i]
            if need_resample:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=MERT_SAMPLE_RATE)
            batch_audio.append(audio)

        # The processor takes a list — pad/truncate to the same length
        inputs = processor(
            batch_audio,
            sampling_rate=MERT_SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            _, hidden_states = mert_forward_hidden_states(model, inputs)
        # hidden_states: tuple (batch, T, hidden_size) × n_layers

        if layer == "all":
            stacked = torch.stack(hidden_states, dim=0)      # (n_layers, batch, T, H)
            emb_batch = stacked.mean(dim=0).mean(dim=1)      # (batch, H)
        else:
            emb_batch = hidden_states[layer].mean(dim=1)     # (batch, H)

        embeddings[start:end] = emb_batch.cpu().float().numpy()

        if end % 50 == 0 or end == n:
            logger.info(f"MERT extracted: {end}/{n}")

    return embeddings


def mert_forward_hidden_states(model, inputs):
    """
    Runs MERT and returns (outputs, hidden_states) with hidden_states in the exact
    sense of transformers 4.x: a tuple of 1 + num_hidden_layers tensors (batch, T, H) =
    (input of layer 0, outputs of layers 1..L-1, last_hidden_state).

    Why: from transformers 5.x, HubertEncoder no longer collects hidden_states itself
    but relies on the @capture_outputs decorator on HubertModel.forward.
    MERTModel (remote code of m-a-p) overrides forward without that decorator
    ⇒ outputs.hidden_states is always None. They are then collected by hooks on the encoder
    layers. Under transformers 4.x the model returns hidden_states itself and they are used as they are;
    the hooks are skipped. Both paths give the same result.
    """
    layers = model.encoder.layers
    captured = []

    def _pre(_mod, args, kwargs):
        captured.append(args[0] if args else kwargs["hidden_states"])

    def _post(_mod, _args, out):
        captured.append(out[0] if isinstance(out, (tuple, list)) else out)

    handles = [layers[0].register_forward_pre_hook(_pre, with_kwargs=True)]
    handles += [layer.register_forward_hook(_post) for layer in layers]
    try:
        outputs = model(**inputs, output_hidden_states=True)
    finally:
        for h in handles:
            h.remove()
    if getattr(outputs, "hidden_states", None) is not None:
        return outputs, outputs.hidden_states   # transformers 4.x: used as they are

    n_expected = len(layers) + 1
    if len(captured) != n_expected:
        raise RuntimeError(
            f"MERT hooks collected {len(captured)} hidden states, {n_expected} expected "
            "(LayerDrop may be active in training mode)."
        )
    # Last element = last_hidden_state (with do_stable_layer_norm, this is the output
    # of the last layer after encoder.layer_norm), equal to hidden_states[-1] of 4.x.
    hidden_states = tuple(captured[:-1]) + (outputs.last_hidden_state,)
    return outputs, hidden_states


def release_mert():
    """
    Releases the MERT model from GPU/RAM once extraction is done.
    Call after extract_mert_batch() to free VRAM for the Keras training loop.
    """
    global _mert_model, _mert_processor
    import torch
    if _mert_model is not None:
        _mert_model.cpu()
        del _mert_model
        _mert_model = None
    _mert_processor = None
    torch.cuda.empty_cache()
    logger.info("MERT model released from GPU/RAM.")
