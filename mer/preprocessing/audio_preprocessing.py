"""
Audio Preprocessing Module.
Handles: resampling, duration normalization (28s), quality filtering.

Pipeline: original audio → resample to 22,050 Hz → truncate/pad to 28 s → quality filter
"""

import os
import numpy as np
import librosa
import logging
from typing import Tuple, List, Optional, Dict

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    SAMPLE_RATE, TARGET_DURATION, TARGET_LENGTH,
    MIN_SAMPLE_RATE, RMS_PERCENTILE_THRESHOLD
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_audio(file_path: str, sr: int = SAMPLE_RATE) -> Tuple[Optional[np.ndarray], Optional[int]]:
    """
    Loads an audio file and resamples it to the target sr.

    Args:
        file_path: path of the audio file
        sr: target sample rate (default 22050 Hz)

    Returns:
        Tuple (audio_data, sample_rate) or (None, None) if the file is corrupt
    """
    try:
        y, sr_loaded = librosa.load(file_path, sr=sr, mono=True)
        return y, sr
    except Exception as e:
        logger.warning(f"Cannot read file: {file_path}. Error: {e}")
        return None, None


def normalize_duration(y: np.ndarray, target_length: int = TARGET_LENGTH) -> np.ndarray:
    """
    Normalizes the audio to a fixed length (28 s).
    - Longer files: truncated (keeps the beginning, drops the end).
    - Shorter files: zero-padded at the end.

    Args:
        y: audio signal array
        target_length: target number of samples (28 * 22050 = 617400)

    Returns:
        Audio array of normalized length
    """
    current_length = len(y)

    if current_length > target_length:
        # Truncate: keep the beginning, drop the end
        y = y[:target_length]
    elif current_length < target_length:
        # Zero-pad: add silence at the end
        padding = target_length - current_length
        y = np.pad(y, (0, padding), mode='constant', constant_values=0)

    return y


def compute_rms_energy(y: np.ndarray) -> float:
    """
    Computes the mean RMS energy of the whole audio signal.

    Args:
        y: audio signal array

    Returns:
        Mean RMS value
    """
    rms = librosa.feature.rms(y=y)[0]
    return np.mean(rms)


def check_audio_quality(
    file_path: str,
    sr: int = SAMPLE_RATE
) -> Tuple[bool, str]:
    """
    Checks the quality of an audio file on 3 criteria:
    1. Whether the file can be read (corrupt check)
    2. Original sample rate >= the minimum threshold
    3. RMS energy (checked once the threshold of the whole dataset is known)

    Args:
        file_path: path of the audio file
        sr: target sample rate

    Returns:
        Tuple (is_valid, reason)
    """
    # Criterion 1: can the file be read
    try:
        y_native, sr_native = librosa.load(file_path, sr=None, mono=True)
    except Exception as e:
        return False, f"corrupt: {e}"

    # Criterion 2: original sample rate
    if sr_native < MIN_SAMPLE_RATE:
        return False, f"low_sr: {sr_native} < {MIN_SAMPLE_RATE}"

    return True, "ok"


def filter_dataset_by_quality(
    file_paths: List[str],
    labels: List[int],
    return_audio: bool = False,
    rms_filter: bool = True,
) -> Tuple:
    """
    Filters the whole dataset by quality (single pass: each file is loaded once).
    Step 1: load once at the native SR → corrupt + low sr check → resample + normalize.
    Step 2: RMS threshold (5th percentile) over the valid files.
    Step 3: remove the files with RMS below the threshold.

    Args:
        file_paths:    list of audio paths
        labels:        list of the corresponding labels
        return_audio:  if True, also returns the array of preprocessed waveforms (4th element)
                       signature: (valid_paths, valid_labels, rejected, X_audio)
                       if False (default), returns only (valid_paths, valid_labels, rejected)

    Returns:
        return_audio=False: (valid_paths, valid_labels, filter_report)
        return_audio=True:  (valid_paths, valid_labels, filter_report, X_audio np.ndarray float32)
    """
    logger.info(f"Starting the quality filter on {len(file_paths)} files...")

    # Single pass: load once at the native SR, check, resample, normalize, cache
    valid_paths_step1  = []
    valid_labels_step1 = []
    valid_wavs_step1   = []
    rejected = []

    for fp, label in zip(file_paths, labels):
        try:
            y_native, sr_native = librosa.load(fp, sr=None, mono=True)
        except Exception as e:
            rejected.append({"file": fp, "reason": f"corrupt: {e}"})
            logger.warning(f"Removed: {os.path.basename(fp)} — corrupt: {e}")
            continue

        if sr_native < MIN_SAMPLE_RATE:
            rejected.append({"file": fp, "reason": f"low_sr: {sr_native} < {MIN_SAMPLE_RATE}"})
            logger.warning(f"Removed: {os.path.basename(fp)} — low_sr: {sr_native}")
            continue

        # Inline resampling (no second load)
        if sr_native != SAMPLE_RATE:
            y = librosa.resample(y_native, orig_sr=sr_native, target_sr=SAMPLE_RATE)
        else:
            y = y_native

        y = normalize_duration(y)
        valid_paths_step1.append(fp)
        valid_labels_step1.append(label)
        valid_wavs_step1.append(y)

    logger.info(
        f"Step 1: {len(valid_paths_step1)}/{len(file_paths)} files "
        f"pass the corrupt + sr filter. Removed {len(rejected)} files."
    )

    # RMS of the loaded waveforms (no second load)
    rms_values = np.array([compute_rms_energy(w) for w in valid_wavs_step1])
    rms_threshold = np.percentile(rms_values, RMS_PERCENTILE_THRESHOLD)
    logger.info(f"RMS threshold (percentile {RMS_PERCENTILE_THRESHOLD}): {rms_threshold:.6f}")

    # RMS filter
    valid_paths_final  = []
    valid_labels_final = []
    valid_wavs_final   = []

    for fp, label, wav, rms_val in zip(
        valid_paths_step1, valid_labels_step1, valid_wavs_step1, rms_values
    ):
        # rms_filter=False (experiment without the RMS filter): keeps the low-energy clips, but still
        # records them in the report with the reason "low_rms" to show which clips would have been removed.
        if rms_val < rms_threshold:
            rejected.append({"file": fp, "reason": f"low_rms: {rms_val:.6f} < {rms_threshold:.6f}"})
        if rms_val >= rms_threshold or not rms_filter:
            valid_paths_final.append(fp)
            valid_labels_final.append(label)
            valid_wavs_final.append(wav)
        else:
            logger.warning(f"Removed (RMS): {os.path.basename(fp)} — RMS={rms_val:.6f}")

    logger.info(
        f"Step 2: {len(valid_paths_final)}/{len(valid_paths_step1)} files "
        f"pass the RMS filter. Total removed: {len(rejected)} files."
    )

    from collections import Counter
    dist = Counter(valid_labels_final)
    logger.info(f"Distribution after filtering: {dict(sorted(dist.items()))}")

    if return_audio:
        X_audio = np.array(valid_wavs_final, dtype=np.float32)
        return valid_paths_final, valid_labels_final, rejected, X_audio
    return valid_paths_final, valid_labels_final, rejected


def preprocess_single_audio(file_path: str) -> Optional[np.ndarray]:
    """
    Complete preprocessing pipeline for 1 audio file:
    load → resample → normalize duration.

    Args:
        file_path: path of the audio file

    Returns:
        Processed audio array (28 s, 22050 Hz, mono) or None on error
    """
    y, sr = load_audio(file_path)
    if y is None:
        return None
    y = normalize_duration(y)
    return y


def preprocess_dataset(
    file_paths: List[str],
    labels: List[int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Preprocesses the whole dataset: load, resample, normalize the duration.

    Args:
        file_paths: list of audio paths that passed the quality filter
        labels: list of the corresponding labels

    Returns:
        Tuple (X_audio, y_labels) as numpy arrays
    """
    X_audio = []
    y_valid = []

    for i, (fp, label) in enumerate(zip(file_paths, labels)):
        y = preprocess_single_audio(fp)
        if y is not None:
            X_audio.append(y)
            y_valid.append(label)

        if (i + 1) % 100 == 0:
            logger.info(f"Processed {i + 1}/{len(file_paths)} files")

    logger.info(f"Preprocessing done: {len(X_audio)} files succeeded")
    return np.array(X_audio), np.array(y_valid)


if __name__ == "__main__":
    # Test with 1 file (if available)
    print(f"Target duration: {TARGET_DURATION}s")
    print(f"Target samples: {TARGET_LENGTH}")
    print(f"Sample rate: {SAMPLE_RATE} Hz")
    print("Audio preprocessing module loaded successfully.")
