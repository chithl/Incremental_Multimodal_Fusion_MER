"""
CSV Feature Extraction Module (E1).
Extracts ZCR, RMS, MFCC (+ delta + delta-delta) from the audio signal.
Uses summary statistics (mean, std) over the time axis.

Output: 124-dimensional vector per sample
  - ZCR:          2 (mean, std)
  - RMS:          2 (mean, std)
  - MFCC (20):   40 (mean, std)
  - Delta (20):  40 (mean, std)
  - Delta2 (20): 40 (mean, std)

Ref:
- Panda & Paiva (2012): summary statistics of audio features
- "Comparison and Analysis of Deep Audio Embeddings for MER":
  "We first calculate the time derivatives of the given MFCCs
   and then take the mean and standard deviation over the time axis."
"""

import numpy as np
import librosa
import logging
from typing import Optional
from sklearn.preprocessing import StandardScaler

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    SAMPLE_RATE, MFCC_N_MFCC, MFCC_USE_DELTA,
    MFCC_FRAME_LENGTH, MFCC_HOP_LENGTH
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _summarize(feature_matrix: np.ndarray) -> np.ndarray:
    """
    Computes summary statistics (mean, std) over the time axis.

    Args:
        feature_matrix: shape (n_features, n_frames) or (n_frames,)

    Returns:
        1-D vector: [mean_1, std_1, mean_2, std_2, ...]
        If the input shape is (n_features, n_frames): output length = n_features × 2
        If the input shape is (n_frames,): output length = 2
    """
    if feature_matrix.ndim == 1:
        feature_matrix = feature_matrix[np.newaxis, :]  # (1, n_frames)

    means = np.mean(feature_matrix, axis=1)
    stds = np.std(feature_matrix, axis=1)

    # Interleave: [mean_1, std_1, mean_2, std_2, ...]
    summary = np.empty(len(means) + len(stds), dtype=np.float64)
    summary[0::2] = means
    summary[1::2] = stds

    return summary


def extract_features_single(
    y: np.ndarray,
    sr: int = SAMPLE_RATE
) -> np.ndarray:
    """
    Feature extraction pipeline for 1 audio sample.
    Computes the STFT/spectrogram once for the shared functions,
    then the summary statistics (mean, std) over the time axis.

    Args:
        y: audio signal (1-D array, already normalized to target_length)
        sr: sample rate

    Returns:
        Feature vector 1-D, shape (124,) khi MFCC_USE_DELTA=True,
        or (44,) when MFCC_USE_DELTA=False.
    """
    # 1. STFT and power spectrum (reused for MFCC and RMS)
    stft_matrix = librosa.stft(
        y, n_fft=MFCC_FRAME_LENGTH, hop_length=MFCC_HOP_LENGTH
    )
    S, _ = librosa.magphase(stft_matrix)
    power_spec = S ** 2

    # 2. ZCR — shape (1, n_frames) → summarize → (2,)
    zcr = librosa.feature.zero_crossing_rate(
        y, frame_length=MFCC_FRAME_LENGTH, hop_length=MFCC_HOP_LENGTH
    )
    zcr_summary = _summarize(np.squeeze(zcr))

    # 3. RMS — from the magnitude matrix S → shape (1, n_frames) → summarize → (2,)
    rms = librosa.feature.rms(
        S=S, frame_length=MFCC_FRAME_LENGTH, hop_length=MFCC_HOP_LENGTH
    )
    rms_summary = _summarize(np.squeeze(rms))

    # 4. MFCC — from the power spectrum → shape (n_mfcc, n_frames)
    mel_spec = librosa.feature.melspectrogram(
        S=power_spec, sr=sr,
        n_fft=MFCC_FRAME_LENGTH, hop_length=MFCC_HOP_LENGTH
    )
    mfcc = librosa.feature.mfcc(
        S=librosa.power_to_db(mel_spec), n_mfcc=MFCC_N_MFCC
    )
    mfcc_summary = _summarize(mfcc)  # (n_mfcc, n_frames) → (n_mfcc × 2,)

    # 5. Delta + delta-delta (if enabled)
    if MFCC_USE_DELTA:
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        delta_summary = _summarize(delta)    # (n_mfcc × 2,)
        delta2_summary = _summarize(delta2)  # (n_mfcc × 2,)
        features = np.hstack([
            zcr_summary, rms_summary,
            mfcc_summary, delta_summary, delta2_summary
        ])
    else:
        features = np.hstack([zcr_summary, rms_summary, mfcc_summary])

    return features


def extract_features_batch(
    X_audio: np.ndarray,
    sr: int = SAMPLE_RATE
) -> np.ndarray:
    """
    Extracts the features of the whole audio array.

    Args:
        X_audio: array shape (n_samples, target_length)
        sr: sample rate

    Returns:
        Feature matrix shape (n_samples, n_features)
    """
    features_list = []
    for i in range(len(X_audio)):
        feat = extract_features_single(X_audio[i], sr)
        features_list.append(feat)
        if (i + 1) % 100 == 0:
            logger.info(f"Extracted features: {i + 1}/{len(X_audio)}")

    features_array = np.array(features_list)
    logger.info(
        f"Feature extraction done: "
        f"{features_array.shape[0]} samples × {features_array.shape[1]} features"
    )
    return features_array


def scale_features(
    X_train: np.ndarray,
    X_val: np.ndarray
) -> tuple:
    """
    Standardizes features with StandardScaler.
    Fitted on train, transforms both train and val to avoid data leakage.

    Args:
        X_train: training features (n_train, n_features)
        X_val: validation features (n_val, n_features)

    Returns:
        Tuple (X_train_scaled, X_val_scaled, scaler)
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    return X_train_scaled, X_val_scaled, scaler


if __name__ == "__main__":
    print("Testing CSV feature extraction (summary statistics)...")
    duration = 28
    t = np.linspace(0, duration, SAMPLE_RATE * duration, endpoint=False)
    y_test = 0.5 * np.sin(2 * np.pi * 440 * t)

    features = extract_features_single(y_test, SAMPLE_RATE)
    print(f"Feature vector shape: {features.shape}")

    # Breakdown
    n_mfcc = MFCC_N_MFCC
    expected = 2 + 2 + n_mfcc * 2  # ZCR + RMS + MFCC
    if MFCC_USE_DELTA:
        expected += n_mfcc * 2 + n_mfcc * 2  # delta + delta2
    print(f"Expected dimension: {expected}")
    assert features.shape[0] == expected, (
        f"Mismatch: got {features.shape[0]}, expected {expected}"
    )
    print("CSV feature extraction module loaded successfully.")