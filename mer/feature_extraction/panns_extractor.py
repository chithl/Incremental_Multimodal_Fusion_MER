"""
PANNs Feature Extraction Module (E4).
Extracts 2048-d embeddings from the pretrained PANNs CNN14.

Pipeline (mirror VGGish interface):
  Audio → resample 16 kHz → chunk theo PANNS_PATCH_DURATION
  → PANNs CNN14 → 2048-d embedding/chunk
  For 28 s of audio, chunk=2s → 14 patches → sequence (14, 2048)

Model: CNN14 of the 16 kHz PANNs release, checkpoint Cnn14_16k_mAP=0.438.pth
  (Zenodo 3987831), with its own front end: sample_rate 16000, window 512, hop 160,
  64 mel bins, fmin 50 Hz, fmax 8000 Hz (audioset_tagging_cnn README, "16 kHz model").
  The network definition comes from the panns_inference package (pip install panns_inference);
  its AudioTagging class is NOT used, because it always builds the 32 kHz CNN14.
  The checkpoint is read from PANNS_CHECKPOINT if present, else from ~/panns_data/, and is
  downloaded there if absent. No fallback: if it cannot be loaded, the run stops.

Output for the downstream models (same interface as VGGish):
  - FC:    average pooling → (2048,)
  - CNN1D: keeps the sequence   → (n_patches, 2048)
  - LSTM:  keeps the sequence   → (n_patches, 2048)

Ref: Kong et al. (2020) "PANNs: Large-Scale Pretrained Audio Neural Networks
     for Audio Pattern Recognition." IEEE/ACM TASLP.
     Checkpoint: https://zenodo.org/record/3987831
"""

import numpy as np
import librosa
import logging
import os
import sys
from typing import Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    SAMPLE_RATE,
    PANNS_SAMPLE_RATE,
    PANNS_EMBEDDING_DIM,
    PANNS_PATCH_DURATION,
    PANNS_CHECKPOINT,
    PANNS_WINDOW_SIZE,
    PANNS_HOP_SIZE,
    PANNS_MEL_BINS,
    PANNS_FMIN,
    PANNS_FMAX,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_panns_model = None
_panns_device = "cpu"
_PANNS_CHECKPOINT_URL = "https://zenodo.org/record/3987831/files/Cnn14_16k_mAP%3D0.438.pth?download=1"
_PANNS_CLASSES = 527  # AudioSet


def _panns_checkpoint_path() -> str:
    """PANNS_CHECKPOINT if it exists (data directory, read only), else ~/panns_data/<same name>,
    downloaded there if absent."""
    if os.path.isfile(PANNS_CHECKPOINT):
        return PANNS_CHECKPOINT
    path = os.path.join(os.path.expanduser("~"), "panns_data", os.path.basename(PANNS_CHECKPOINT))
    if not os.path.isfile(path):
        import urllib.request
        os.makedirs(os.path.dirname(path), exist_ok=True)
        logger.info(f"Downloading the PANNs checkpoint from {_PANNS_CHECKPOINT_URL} (~360 MB)...")
        urllib.request.urlretrieve(_PANNS_CHECKPOINT_URL, path + ".part")
        os.replace(path + ".part", path)
    return path


def _get_panns_model():
    """CNN14 with the 16 kHz front end + checkpoint Cnn14_16k_mAP=0.438.pth, in eval mode."""
    global _panns_model, _panns_device
    if _panns_model is not None:
        return _panns_model
    import torch
    try:
        from panns_inference.models import Cnn14
    except ImportError as e:
        raise RuntimeError("E4 needs the panns_inference package for the CNN14 definition: "
                           "pip install panns_inference") from e

    model = Cnn14(sample_rate=PANNS_SAMPLE_RATE, window_size=PANNS_WINDOW_SIZE,
                  hop_size=PANNS_HOP_SIZE, mel_bins=PANNS_MEL_BINS, fmin=PANNS_FMIN,
                  fmax=PANNS_FMAX, classes_num=_PANNS_CLASSES)
    ckpt = _panns_checkpoint_path()
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])  # strict: every weight must match
    _panns_device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(_panns_device).eval()
    _panns_model = model
    logger.info(f"PANNs CNN14 (16 kHz) loaded from {ckpt} on {_panns_device}")
    return _panns_model


def _extract_clip_embedding(y_16k: np.ndarray) -> np.ndarray:
    """
    Extracts 1 2048-d embedding from 1 audio segment at 16 kHz.

    Args:
        y_16k: audio signal at 16000 Hz

    Returns:
        embedding shape (2048,)
    """
    import torch
    model = _get_panns_model()
    with torch.no_grad():
        waveform = torch.tensor(y_16k[np.newaxis, :], dtype=torch.float32, device=_panns_device)
        output = model(waveform, None)
    return output["embedding"][0].detach().cpu().numpy()  # (2048,)


def extract_panns_embeddings_single(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    patch_duration: float = PANNS_PATCH_DURATION,
) -> np.ndarray:
    """
    Extracts PANNs embeddings per patch (like VGGish).

    Args:
        y: audio signal (22050 Hz, normalized to 28 s)
        sr: original sample rate
        patch_duration: length of each chunk in seconds

    Returns:
        Embeddings shape (n_patches, 2048)
    """
    # Resample to 16000 Hz
    if sr != PANNS_SAMPLE_RATE:
        y_16k = librosa.resample(y, orig_sr=sr, target_sr=PANNS_SAMPLE_RATE)
    else:
        y_16k = y

    chunk_size = int(patch_duration * PANNS_SAMPLE_RATE)
    n_samples = len(y_16k)
    n_patches = max(1, n_samples // chunk_size)

    embeddings = []
    for i in range(n_patches):
        start = i * chunk_size
        end = start + chunk_size
        chunk = y_16k[start:end]
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
        emb = _extract_clip_embedding(chunk)
        embeddings.append(emb)

    return np.array(embeddings)  # (n_patches, 2048)


def extract_panns_batch(
    X_audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    target_patches: Optional[int] = None,
) -> np.ndarray:
    """
    Extracts PANNs embeddings for a batch of audio.
    Same interface as extract_vggish_batch.

    Args:
        X_audio: array audio (n_samples, target_length)
        sr: sample rate
        target_patches: target number of patches. If None, the median.

    Returns:
        Embeddings shape (n_samples, target_patches, 2048)
    """
    all_embeddings = []

    for i in range(len(X_audio)):
        emb = extract_panns_embeddings_single(X_audio[i], sr)
        all_embeddings.append(emb)
        if (i + 1) % 50 == 0:
            logger.info(f"PANNs extracted: {i + 1}/{len(X_audio)}")

    patch_counts = [e.shape[0] for e in all_embeddings]
    if target_patches is None:
        target_patches = int(np.median(patch_counts))

    logger.info(
        f"PANNs patch counts: min={min(patch_counts)}, max={max(patch_counts)}, "
        f"target={target_patches}"
    )

    padded = np.zeros((len(all_embeddings), target_patches, PANNS_EMBEDDING_DIM))
    for i, emb in enumerate(all_embeddings):
        n = min(emb.shape[0], target_patches)
        padded[i, :n, :] = emb[:n]

    logger.info(f"PANNs batch output shape: {padded.shape}")
    return padded


# ── Same interface as vggish_extractor ──────────────────────────

def prepare_for_fc(embeddings: np.ndarray) -> np.ndarray:
    """(n, n_patches, 2048) → (n, 2048) qua average pooling."""
    return np.mean(embeddings, axis=1)


def prepare_for_lstm(embeddings: np.ndarray) -> np.ndarray:
    """(n, n_patches, 2048) → unchanged for LSTM / CNN1D."""
    return embeddings


if __name__ == "__main__":
    print("Testing PANNs extractor...")
    sr = SAMPLE_RATE
    y_test = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 28, sr * 28))
    emb = extract_panns_embeddings_single(y_test, sr)
    print(f"PANNs embeddings: {emb.shape}")
    batch = emb[np.newaxis, ...]
    print(f"FC input: {prepare_for_fc(batch).shape}")
    print(f"LSTM input: {prepare_for_lstm(batch).shape}")
