"""
Mel Spectrogram Feature Extraction Module (E5).
Turns audio into Mel spectrograms as Numpy arrays.

Parameters (shared):
  sr=22050, n_fft=2048, hop_length=512, n_mels=128, fmin=20, fmax=11025
  → Output shape: (128, ~1212) for audio 28s

Inputs for 4 models:
  - FC: average pooling over time → (128,)
  - CNN_2D: unchanged → (128, 1212, 1)
  - VGG16 / MobileNetV2: resize + 3 channels → (224, 224, 3)
"""

import numpy as np
import librosa
import logging
from typing import Tuple
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    SAMPLE_RATE, MEL_N_FFT, MEL_HOP_LENGTH,
    MEL_N_MELS, MEL_FMIN, MEL_FMAX,
    TRANSFER_INPUT_SHAPE, MEL_MULTISCALE_N_FFTS,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def extract_mel_spectrogram(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_fft: int = MEL_N_FFT,
    hop_length: int = MEL_HOP_LENGTH,
    n_mels: int = MEL_N_MELS,
    fmin: float = MEL_FMIN,
    fmax: float = MEL_FMAX
) -> np.ndarray:
    """
    Extracts the log Mel spectrogram of an audio signal.
    """
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax
    )
    # ref=1.0 keeps the energy consistent before the global normalization
    log_mel = librosa.power_to_db(mel_spec, ref=1.0)
    return log_mel


def extract_mel_batch(
    X_audio: np.ndarray,
    sr: int = SAMPLE_RATE
) -> np.ndarray:
    """
    Extracts mel spectrograms for a batch of audio.
    Pads/truncates the time axis so that all have the same shape.
    """
    all_specs = []
    max_time = 0

    for i in range(len(X_audio)):
        spec = extract_mel_spectrogram(X_audio[i], sr)
        all_specs.append(spec)
        max_time = max(max_time, spec.shape[1])

        if (i + 1) % 100 == 0:
            logger.info(f"Mel spectrogram extracted: {i + 1}/{len(X_audio)}")

    padded = np.zeros((len(all_specs), MEL_N_MELS, max_time))
    for i, spec in enumerate(all_specs):
        padded[i, :, :spec.shape[1]] = spec

    logger.info(
        f"Mel batch shape: {padded.shape} "
        f"({padded.shape[0]} samples x {padded.shape[1]} mels x {padded.shape[2]} frames)"
    )
    return padded


def normalize_mel_batch(
    X_train_mel: np.ndarray,
    X_val_mel: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Normalizes mel spectrograms (global normalization).
    The statistics come from the training data only, so there is no data leakage.
    """
    global_mean = X_train_mel.mean()
    global_std = X_train_mel.std()
    if global_std == 0:
        global_std = 1.0

    X_train_norm = (X_train_mel - global_mean) / global_std
    X_val_norm = (X_val_mel - global_mean) / global_std
    return X_train_norm, X_val_norm, global_mean, global_std


def prepare_for_fc(mel_specs: np.ndarray) -> np.ndarray:
    """
    FC: mean + std over the time axis.

    Single-scale (n, 128, T) → (n, 256)
    Multi-scale  (n, 128, T, C) → (n, 256 * C)  — each channel concatenated separately
    """
    if mel_specs.ndim == 4:
        # multiscale: (n, 128, T, C) → per channel mean+std → concat
        channels = []
        for c in range(mel_specs.shape[-1]):
            s = mel_specs[..., c]  # (n, 128, T)
            channels.append(np.concatenate([
                np.mean(s, axis=2),
                np.std(s, axis=2),
            ], axis=1))
        return np.concatenate(channels, axis=1)  # (n, 256*C)
    # single-scale
    return np.concatenate([
        np.mean(mel_specs, axis=2),
        np.std(mel_specs, axis=2),
    ], axis=1)


def prepare_for_cnn2d(mel_specs: np.ndarray) -> np.ndarray:
    """
    CNN_2D: adds the channel dimension.
    If mel_specs already has 4 dimensions (multiscale), it is returned unchanged.
    """
    if mel_specs.ndim == 4:
        return mel_specs  # (n, 128, T, 3) — multiscale already has channels
    return mel_specs[..., np.newaxis]  # (n, 128, T, 1)


def extract_mel_multiscale_batch(
    X_audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_ffts: list = None,
) -> np.ndarray:
    """
    Extracts multi-scale Mel spectrograms for a batch of audio (optional variant of E5, not used in the paper).
    3 resolution: fine (n_fft=512), standard (2048), coarse (8192).
    All use the same hop_length=512 → the same T frames.

    Returns:
        shape (n_samples, n_mels, T, len(n_ffts)) — compatible with a 3-channel CNN2D,
        or with transfer learning (224, 224, 3) after resizing.
    """
    if n_ffts is None:
        n_ffts = MEL_MULTISCALE_N_FFTS

    all_scales = []  # list of (n_samples, n_mels, T) per scale
    for n_fft in n_ffts:
        scale_specs = []
        for i in range(len(X_audio)):
            spec = librosa.power_to_db(
                librosa.feature.melspectrogram(
                    y=X_audio[i], sr=sr,
                    n_fft=n_fft,
                    hop_length=MEL_HOP_LENGTH,
                    n_mels=MEL_N_MELS,
                    fmin=MEL_FMIN,
                    fmax=MEL_FMAX,
                ),
                ref=1.0,
            )
            scale_specs.append(spec)
        all_scales.append(np.array(scale_specs))  # (n, 128, T)

    # Pad/truncate to the same T (the smallest T, to avoid padding)
    T_min = min(s.shape[2] for s in all_scales)
    all_scales = [s[:, :, :T_min] for s in all_scales]

    # Stack theo axis channel: (n, 128, T, n_scales)
    result = np.stack(all_scales, axis=-1)
    logger.info(
        f"Multi-scale Mel batch: {result.shape} "
        f"(n_ffts={n_ffts}, T={T_min})"
    )
    return result


def prepare_for_transfer(
    mel_specs: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
    model_name: str = "VGG16",
) -> np.ndarray:
    """
    VGG16/MobileNetV2: resizes the mel spectrograms to (224, 224, 3), then applies the model-specific preprocessing.
    Supports both single-scale (n, H, T) and multi-scale (n, H, T, 3).

    IMPORTANT: VGG16 and MobileNetV2 have different preprocessing:
      - VGG16: subtract ImageNet mean [103.939, 116.779, 123.68], convert RGB→BGR
      - MobileNetV2: scale [0,255] → [-1, 1] by (x/127.5) - 1
    The wrong preprocess_input keeps the model from converging properly.
    """
    import tensorflow as tf

    target_h, target_w = target_size

    if mel_specs.ndim == 3:
        # Single-scale: (n, 128, T) → (n, 128, T, 1) → resize → (n, 224, 224, 1) → repeat 3ch
        specs_4d = mel_specs[..., np.newaxis]
        resized = tf.image.resize(specs_4d, [target_h, target_w], method='bilinear').numpy()
        resized_3ch = np.repeat(resized, 3, axis=-1)
    elif mel_specs.ndim == 4:
        # Multi-scale: (n, 128, T, 3) — already 3 channels, only resize
        resized_3ch = tf.image.resize(mel_specs, [target_h, target_w], method='bilinear').numpy()
    else:
        raise ValueError(f"prepare_for_transfer: input must be 3D or 4D, got {mel_specs.ndim}D {mel_specs.shape}")

    # Scale to [0, 255] before preprocess_input (normalized Mel values may be negative)
    resized_3ch = resized_3ch - resized_3ch.min()
    max_val = resized_3ch.max()
    if max_val > 0:
        resized_3ch = resized_3ch / max_val * 255.0

    # Model-specific preprocess_input — NOT interchangeable
    if model_name.upper() == "MOBILENETV2":
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    else:  # VGG16 and default
        from tensorflow.keras.applications.vgg16 import preprocess_input
    resized_3ch = preprocess_input(resized_3ch)

    return resized_3ch


if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    print("Testing Mel Spectrogram extraction...")

    sr = SAMPLE_RATE
    y_test = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 28, sr * 28, endpoint=False))
    mel = extract_mel_spectrogram(y_test, sr)
    print(f"Mel spectrogram: {mel.shape}")

    mel_batch = mel[np.newaxis, ...]
    print(f"FC input:       {prepare_for_fc(mel_batch).shape}")
    print(f"CNN_2D input:   {prepare_for_cnn2d(mel_batch).shape}")
    transfer_input = prepare_for_transfer(mel_batch)
    print(f"Transfer input: {transfer_input.shape}")
    print("Mel Spectrogram module loaded successfully.")