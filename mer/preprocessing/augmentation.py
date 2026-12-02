"""
Audio Data Augmentation Module.
Techniques: pitch shifting, time stretching, white noise addition.
Applied ONLY to the training set after the split (no data leakage).

Ref:
- Rossi et al. (2025), EURASIP J. Audio Speech Music Process.:
  pitch shift ±1-2 semitones, time stretch most effective for MER.
- Wu (2026), Construction of music emotion recognition and classification model
  supported by neural networks: Noise Injection, SNR 25 dB Gaussian noise.
- Contrastive self-supervised learning (2022):
  pitch shift {-2,-1,1,2} semitones, time stretch [0.8, 1.2].
"""

import numpy as np
import librosa
import logging
from typing import List, Tuple
from collections import Counter

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    SAMPLE_RATE, TARGET_LENGTH,
    PITCH_SHIFT_RANGE, TIME_STRETCH_RANGE, WHITE_NOISE_SNR_DB
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def add_white_noise(y: np.ndarray, snr_db: float = WHITE_NOISE_SNR_DB) -> np.ndarray:
    """
    Adds Gaussian white noise to the audio signal at a given SNR.

    Args:
        y: audio signal array
        snr_db: Signal-to-Noise Ratio (dB). Higher value = less noise.

    Returns:
        Audio signal with added noise
    """
    # Signal power
    signal_power = np.mean(y ** 2)

    # Noise power from the SNR
    # SNR(dB) = 10 * log10(signal_power / noise_power)
    noise_power = signal_power / (10 ** (snr_db / 10))

    # Gaussian noise
    noise = np.random.normal(0, np.sqrt(noise_power), len(y))

    return y + noise


def pitch_shift(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_steps: int = None
) -> np.ndarray:
    """
    Shifts the pitch of the audio signal.

    Args:
        y: audio signal array
        sr: sample rate
        n_steps: number of semitones. If None, drawn at random
                 from PITCH_SHIFT_RANGE.

    Returns:
        Pitch-shifted audio signal
    """
    if n_steps is None:
        n_steps = np.random.choice(PITCH_SHIFT_RANGE)

    y_shifted = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=n_steps)
    return y_shifted


def time_stretch(y: np.ndarray, rate: float = None) -> np.ndarray:
    """
    Stretches the audio signal in time without changing the pitch.
    After stretching, truncates/pads back to TARGET_LENGTH to keep the input shape constant.

    Args:
        y: audio signal array
        rate: stretch rate (>1 = faster, <1 = slower).
              If None, drawn at random from TIME_STRETCH_RANGE.

    Returns:
        Stretched audio signal, re-normalized to TARGET_LENGTH
    """
    if rate is None:
        rate = np.random.uniform(TIME_STRETCH_RANGE[0], TIME_STRETCH_RANGE[1])

    y_stretched = librosa.effects.time_stretch(y=y, rate=rate)

    # Re-normalize to TARGET_LENGTH after stretching
    if len(y_stretched) > TARGET_LENGTH:
        y_stretched = y_stretched[:TARGET_LENGTH]
    elif len(y_stretched) < TARGET_LENGTH:
        padding = TARGET_LENGTH - len(y_stretched)
        y_stretched = np.pad(y_stretched, (0, padding), mode='constant')

    return y_stretched


def augment_single_audio(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    techniques: List[str] = None
) -> List[Tuple[np.ndarray, str]]:
    """
    Applies the augmentation techniques to 1 audio sample.

    Args:
        y: audio signal array (normalized to 28 s)
        sr: sample rate
        techniques: list of techniques to apply.
                    Default: ["noise", "pitch", "stretch"]

    Returns:
        List of tuples (augmented_audio, technique_name)
    """
    if techniques is None:
        techniques = ["noise", "pitch", "stretch"]

    augmented = []

    for tech in techniques:
        if tech == "noise":
            y_aug = add_white_noise(y)
            augmented.append((y_aug, "noise"))

        elif tech == "pitch":
            y_aug = pitch_shift(y, sr)
            augmented.append((y_aug, "pitch"))

        elif tech == "stretch":
            y_aug = time_stretch(y)
            augmented.append((y_aug, "stretch"))

        elif tech == "pitch_noise":
            # Combination: pitch shift first, then noise
            y_pitched = pitch_shift(y, sr)
            y_aug = add_white_noise(y_pitched)
            augmented.append((y_aug, "pitch_noise"))

    return augmented


def augment_train_set(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_aware: bool = True,
    techniques: List[str] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Augments the whole training set.
    If class_aware=True: augments more for classes with few samples
    and less for classes with many samples, towards balance.

    Args:
        X_train: array audio train (n_samples, target_length)
        y_train: array of training labels (n_samples,)
        class_aware: balances the classes through augmentation
        techniques: list of augmentation techniques

    Returns:
        Tuple (X_augmented, y_augmented) including the original data
    """
    if techniques is None:
        techniques = ["noise", "pitch", "stretch"]

    X_aug_all = list(X_train)
    y_aug_all = list(y_train)

    class_counts = Counter(y_train)
    max_count = max(class_counts.values())

    logger.info(f"Training distribution before augmentation: {dict(sorted(class_counts.items()))}")

    if class_aware:
        # Class-aware augmentation: augment towards balance
        for cls in sorted(class_counts.keys()):
            cls_indices = np.where(y_train == cls)[0]
            current_count = class_counts[cls]

            # Number of samples to add to reach max_count
            # Each original sample yields len(techniques) augmented versions
            # Samples to augment are drawn at random
            n_needed = max_count - current_count
            if n_needed <= 0:
                # The class already reaches the maximum; still augment one round for robustness
                n_needed = min(len(cls_indices), len(techniques))

            # Draw n_needed indices at random (with repetition if needed)
            selected_indices = np.random.choice(
                cls_indices,
                size=n_needed,
                replace=(n_needed > len(cls_indices))
            )

            for idx in selected_indices:
                y_original = X_train[idx]
                # One technique drawn at random for each sample
                tech = np.random.choice(techniques)
                aug_results = augment_single_audio(
                    y_original,
                    techniques=[tech]
                )
                for y_aug, tech_name in aug_results:
                    X_aug_all.append(y_aug)
                    y_aug_all.append(cls)

    else:
        # Uniform augmentation: every sample augmented the same way
        for i in range(len(X_train)):
            aug_results = augment_single_audio(
                X_train[i],
                techniques=techniques
            )
            for y_aug, tech_name in aug_results:
                X_aug_all.append(y_aug)
                y_aug_all.append(y_train[i])

    X_augmented = np.array(X_aug_all)
    y_augmented = np.array(y_aug_all)

    aug_counts = Counter(y_augmented)
    logger.info(f"Training distribution after augmentation: {dict(sorted(aug_counts.items()))}")
    logger.info(
        f"Total samples: {len(y_train)} → {len(y_augmented)} "
        f"(+{len(y_augmented) - len(y_train)} augmented)"
    )

    return X_augmented, y_augmented


def augment_new_only(
    X_all: np.ndarray,
    train_idx: np.ndarray,
    y_train: np.ndarray,
    class_aware: bool = True,
    techniques: List[str] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Like augment_train_set() but returns only the NEW SAMPLES, without the originals,
    and takes the waveforms by index instead of receiving a copy of the training set.

    Why: a configuration that already has features for the whole dataset (like E5
    with X_mel_all) needs only the waveforms of the ~100 augmented samples. Calling
    augment_train_set() there wastes two large copies:
      - the input X_all[train_idx]  ~1.58 GB for 685 clips of 28 seconds
      - the output with the originals  another ~1.58 GB, then thrown away
    On the 857 MIREX clips, avoiding both lowers the peak memory by about 3.2 GB
    per fold.

    The order and the sampling distribution are exactly those of augment_train_set(), so the results are
    statistically equivalent.

    Args:
        X_all:     all waveforms (n_total, target_length), never copied
        train_idx: indices of the training samples in X_all
        y_train:   training labels, in the order of train_idx
        class_aware, techniques: as in augment_train_set()

    Returns:
        Tuple (X_new, y_new) with the augmented samples only. Empty if none is generated.
    """
    if techniques is None:
        techniques = ["noise", "pitch", "stretch"]

    train_idx = np.asarray(train_idx)
    y_train = np.asarray(y_train)
    X_new, y_new = [], []

    class_counts = Counter(y_train)
    max_count = max(class_counts.values())
    logger.info(f"Training distribution before augmentation: {dict(sorted(class_counts.items()))}")

    if class_aware:
        for cls in sorted(class_counts.keys()):
            cls_local = np.where(y_train == cls)[0]
            n_needed = max_count - class_counts[cls]
            if n_needed <= 0:
                n_needed = min(len(cls_local), len(techniques))

            selected_local = np.random.choice(
                cls_local, size=n_needed, replace=(n_needed > len(cls_local))
            )
            for local_i in selected_local:
                # Materializes ONE clip at a time (~2.4 MB)
                wav = X_all[train_idx[local_i]]
                tech = np.random.choice(techniques)
                for y_aug, _ in augment_single_audio(wav, techniques=[tech]):
                    X_new.append(y_aug)
                    y_new.append(cls)
    else:
        for local_i in range(len(train_idx)):
            wav = X_all[train_idx[local_i]]
            for y_aug, _ in augment_single_audio(wav, techniques=techniques):
                X_new.append(y_aug)
                y_new.append(y_train[local_i])

    if not X_new:
        logger.info("No augmented sample generated")
        return np.empty((0,) + X_all.shape[1:], dtype=X_all.dtype), np.empty(0, dtype=y_train.dtype)

    X_new = np.asarray(X_new, dtype=X_all.dtype)
    y_new = np.asarray(y_new, dtype=y_train.dtype)
    total = len(y_train) + len(y_new)
    logger.info(
        f"Training distribution after augmentation: "
        f"{dict(sorted(Counter(np.concatenate([y_train, y_new])).items()))}"
    )
    logger.info(f"Total samples: {len(y_train)} → {total} (+{len(y_new)} augmented)")
    return X_new, y_new


if __name__ == "__main__":
    # Test the augmentation on synthetic data
    print("Testing augmentation module...")

    # Synthetic 28 s audio
    duration = 28
    sr = SAMPLE_RATE
    t = np.linspace(0, duration, sr * duration, endpoint=False)
    y_test = 0.5 * np.sin(2 * np.pi * 440 * t)  # sine wave 440Hz

    print(f"Original shape: {y_test.shape}")

    # Test each technique
    y_noise = add_white_noise(y_test)
    print(f"After noise: shape={y_noise.shape}, "
          f"SNR check: original_rms={np.sqrt(np.mean(y_test**2)):.4f}, "
          f"noised_rms={np.sqrt(np.mean(y_noise**2)):.4f}")

    y_pitched = pitch_shift(y_test, sr, n_steps=2)
    print(f"After pitch shift (+2): shape={y_pitched.shape}")

    y_stretched = time_stretch(y_test, rate=0.9)
    print(f"After time stretch (0.9): shape={y_stretched.shape}")

    print("Augmentation module loaded successfully.")
