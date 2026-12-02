import numpy as np
import librosa
import logging
from tqdm import tqdm

from preprocessing.audio_preprocessing import preprocess_single_audio
from configs.config import (
    HANDCRAFTED_EXT_N_FFT,
    HANDCRAFTED_EXT_HOP_LENGTH,
    HANDCRAFTED_EXT_MFCC_N_MFCC,
    HANDCRAFTED_EXT_N_MELS,
    HANDCRAFTED_EXT_USE_STD,
    HANDCRAFTED_EXT_USE_DELTA_MFCC,
)

logger = logging.getLogger(__name__)

# Total number of features (update when the configuration changes):
# MFCC: 40 mean + [40 std] + [40 delta_mean] = 40/80/120
# Mel : 64 mean + [64 std]                   = 64/128
# Chroma: 12 mean + [12 std]                 = 12/24
# Tonnetz: 6 mean + [6 std]                  = 6/12
# SpContrast: 7 mean + [7 std]               = 7/14
# ZCR: mean + std = 2, RMS: mean + std = 2
# SpCentroid: mean + std = 2, SpBandwidth: mean + std = 2
# Tempo: 1
# Default (USE_STD=True, USE_DELTA_MFCC=True): 120+128+24+12+14+9 = 307


def extract_audio_features_mer(waveform, sr=22050):
    """
    Extracts audio features for Music Emotion Recognition.
    Extends the feature set of Islam et al. (2024):
      - adds std to capture temporal variance (important for music)
      - adds delta MFCC to capture temporal dynamics
      - adds ZCR, RMS, SpCentroid, SpBandwidth, Tempo (music-specific)

    Returns: numpy array of shape (N_FEATURES,)
    """
    features = []
    n_fft = HANDCRAFTED_EXT_N_FFT
    hop_length = HANDCRAFTED_EXT_HOP_LENGTH

    # 1. MFCC
    mfcc = librosa.feature.mfcc(
        y=waveform, sr=sr, n_mfcc=HANDCRAFTED_EXT_MFCC_N_MFCC,
        n_fft=n_fft, hop_length=hop_length,
    )
    features.append(np.mean(mfcc, axis=1))                       # mean: 40
    if HANDCRAFTED_EXT_USE_STD:
        features.append(np.std(mfcc, axis=1))                    # std:  40
    if HANDCRAFTED_EXT_USE_DELTA_MFCC:
        mfcc_delta = librosa.feature.delta(mfcc)
        features.append(np.mean(mfcc_delta, axis=1))             # delta mean: 40

    # 2. Mel-Scaled Spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length,
        n_mels=HANDCRAFTED_EXT_N_MELS,
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    features.append(np.mean(mel_db, axis=1))                     # mean: 64
    if HANDCRAFTED_EXT_USE_STD:
        features.append(np.std(mel_db, axis=1))                  # std:  64

    # 3. Chromagram
    chroma = librosa.feature.chroma_stft(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length,
    )
    features.append(np.mean(chroma, axis=1))                     # mean: 12
    if HANDCRAFTED_EXT_USE_STD:
        features.append(np.std(chroma, axis=1))                  # std:  12

    # 4. Tonal Centroid (Tonnetz)
    chroma_cqt = librosa.feature.chroma_cqt(y=waveform, sr=sr, hop_length=hop_length)
    tonnetz = librosa.feature.tonnetz(chroma=chroma_cqt)
    features.append(np.mean(tonnetz, axis=1))                    # mean: 6
    if HANDCRAFTED_EXT_USE_STD:
        features.append(np.std(tonnetz, axis=1))                 # std:  6

    # 5. Spectral Contrast
    contrast = librosa.feature.spectral_contrast(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length, n_bands=6,
    )
    features.append(np.mean(contrast, axis=1))                   # mean: 7
    if HANDCRAFTED_EXT_USE_STD:
        features.append(np.std(contrast, axis=1))                # std:  7

    # 6. Zero Crossing Rate — separates calm and lively music
    zcr = librosa.feature.zero_crossing_rate(y=waveform, hop_length=hop_length)
    features.append(np.array([np.mean(zcr), np.std(zcr)]))      # 2

    # 7. RMS Energy — loudness
    rms = librosa.feature.rms(y=waveform, hop_length=hop_length)
    features.append(np.array([np.mean(rms), np.std(rms)]))      # 2

    # 8. Spectral Centroid — "centre of mass" of the spectrum
    centroid = librosa.feature.spectral_centroid(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length,
    )
    features.append(np.array([np.mean(centroid), np.std(centroid)]))  # 2

    # 9. Spectral Bandwidth — spread of the spectrum
    bandwidth = librosa.feature.spectral_bandwidth(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length,
    )
    features.append(np.array([np.mean(bandwidth), np.std(bandwidth)]))  # 2

    # 10. Tempo
    # np.squeeze().item() for compatibility with librosa >= 0.10 (tempo may be an ndarray)
    tempo, _ = librosa.beat.beat_track(y=waveform, sr=sr, hop_length=hop_length)
    features.append(np.array([float(np.squeeze(tempo).item() if np.ndim(tempo) > 0 else tempo)]))  # 1

    feature_vector = np.concatenate(features)

    if np.any(np.isnan(feature_vector)) or np.any(np.isinf(feature_vector)):
        feature_vector = np.nan_to_num(feature_vector)

    return feature_vector


def get_feature_dim():
    """Number of features at runtime, from the current configuration."""
    n_mfcc = HANDCRAFTED_EXT_MFCC_N_MFCC
    n_mels = HANDCRAFTED_EXT_N_MELS
    multiplier = 2 if HANDCRAFTED_EXT_USE_STD else 1
    delta = n_mfcc if HANDCRAFTED_EXT_USE_DELTA_MFCC else 0
    return (
        n_mfcc * multiplier + delta   # MFCC
        + n_mels * multiplier          # Mel
        + 12 * multiplier              # Chroma
        + 6 * multiplier               # Tonnetz
        + 7 * multiplier               # SpContrast
        + 2 + 2 + 2 + 2 + 1           # ZCR, RMS, Centroid, Bandwidth, Tempo
    )


def extract_features_batch(file_paths, labels, sr=22050):
    """Processes the whole dataset as a batch."""
    import traceback

    X, y = [], []
    n_expected = get_feature_dim()
    n_errors = 0
    logger.info(f"Feature dim theo config: {n_expected}")

    for idx, path in enumerate(tqdm(file_paths, desc=f"Extracting {n_expected} Features")):
        try:
            waveform = preprocess_single_audio(path)
            if waveform is None:
                continue
            feat = extract_audio_features_mer(waveform, sr)
            if feat.shape[0] != n_expected:
                logger.warning(
                    f"Feature shape mismatch at {path}: got {feat.shape[0]}, expected {n_expected}"
                )
                continue
            X.append(feat)
            y.append(labels[idx])
        except Exception as e:
            n_errors += 1
            if n_errors <= 3:
                # Full traceback of the first 3 errors for debugging
                logger.error(f"Extraction error at {path}:\n{traceback.format_exc()}")
            elif n_errors == 4:
                logger.error("(Further errors are not shown...)")

    if len(X) == 0:
        raise RuntimeError(
            f"No feature could be extracted from {len(file_paths)} files "
            f"({n_errors} errors). See the log above for the traceback."
        )

    logger.info(f"Extraction succeeded: {len(X)}/{len(file_paths)} files, {n_errors} errors")
    return np.array(X), np.array(y)
