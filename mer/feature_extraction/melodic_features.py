"""
Melodic Feature Extraction (E2/25).

Replicates Panda et al. CMMR'2013 Melodic Attributes (MA) using librosa.pyin
instead of the Melodia vamp plugin (not available on Kaggle).

Features extracted per clip (36-d):
  voiced_ratio            (1) — fraction of voiced frames
  f0 stats (voiced)       (6) — mean_hz, std_hz, median_hz, range_st, skewness, kurtosis
  vibrato                 (3) — coverage, rate_hz, extent_st
  interval stats          (2) — mean_abs, std
  interval histogram     (12) — 12 bins over [-12, +12] semitones
  pitch class histogram  (12) — pitch class 0-11

Total: 36 features
"""

import numpy as np
import librosa
import logging

logger = logging.getLogger(__name__)

HOP_LENGTH = 512
F0_FMIN = librosa.note_to_hz("C2")   # ~65 Hz
F0_FMAX = librosa.note_to_hz("C7")   # ~2093 Hz
VIBRATO_LO_HZ = 4.0
VIBRATO_HI_HZ = 9.0
VIBRATO_WIN_S  = 0.2     # seconds — sliding window for coverage
VIBRATO_STD_THRESH = 0.3 # semitones — above this → vibrato
N_MELODIC_FEATURES = 36


def _safe_st(f0_hz: np.ndarray) -> np.ndarray:
    """Hz → semitones relative to E6=440. f0_hz must be > 0."""
    return 12.0 * np.log2(np.maximum(f0_hz, 1e-6) / 440.0)


def _vibrato(voiced_f0: np.ndarray, sr: int):
    """
    Returns (coverage, rate_hz, extent_semitones).
    Needs ≥0.5 s of voiced audio (~22 frames at 22050/512 fps).
    """
    fps = sr / HOP_LENGTH
    N = len(voiced_f0)
    if N < int(fps * 0.5):
        return 0.0, 0.0, 0.0

    st = _safe_st(voiced_f0)
    # Remove linear trend so vibrato oscillation is visible in FFT
    trend = np.polyval(np.polyfit(np.arange(N), st, 1), np.arange(N))
    st_detrended = st - trend

    # FFT
    fft_mag = np.abs(np.fft.rfft(st_detrended))
    freqs   = np.fft.rfftfreq(N, d=1.0 / fps)
    mask    = (freqs >= VIBRATO_LO_HZ) & (freqs <= VIBRATO_HI_HZ)
    if mask.sum() > 0:
        vib_mag  = fft_mag[mask]
        vibrato_rate   = float(freqs[mask][np.argmax(vib_mag)])
        vibrato_extent = float(2.0 * np.max(vib_mag) / N)
    else:
        vibrato_rate = vibrato_extent = 0.0

    # Coverage: fraction of voiced frames where local F0 oscillation > threshold
    win = max(int(fps * VIBRATO_WIN_S), 3)
    if N >= win:
        try:
            from numpy.lib.stride_tricks import sliding_window_view
            windows = sliding_window_view(st_detrended, window_shape=win)
            local_stds = windows.std(axis=-1)
        except Exception:
            local_stds = np.array([
                st_detrended[i:i + win].std()
                for i in range(N - win + 1)
            ])
        vibrato_coverage = float(np.mean(local_stds > VIBRATO_STD_THRESH))
    else:
        vibrato_coverage = 0.0

    return vibrato_coverage, vibrato_rate, vibrato_extent


def extract_melodic_single(y: np.ndarray, sr: int) -> np.ndarray:
    """Extract 36-d melodic feature vector from one audio clip."""
    # F0 via pyin
    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=F0_FMIN, fmax=F0_FMAX, sr=sr, hop_length=HOP_LENGTH,
    )
    voiced_f0   = f0[voiced_flag & ~np.isnan(f0)]
    voiced_ratio = float(voiced_flag.mean())

    # F0 statistics
    if len(voiced_f0) >= 2:
        mu   = float(voiced_f0.mean())
        sig  = float(voiced_f0.std()) + 1e-8
        st_v = _safe_st(voiced_f0)
        z    = (voiced_f0 - mu) / sig
        f0_mean_hz        = mu
        f0_std_hz         = float(voiced_f0.std())
        f0_median_hz      = float(np.median(voiced_f0))
        f0_range_st       = float(st_v.max() - st_v.min())
        f0_skewness       = float(np.mean(z ** 3))
        f0_kurtosis       = float(np.mean(z ** 4) - 3.0)
    else:
        f0_mean_hz = f0_std_hz = f0_median_hz = 0.0
        f0_range_st = f0_skewness = f0_kurtosis = 0.0

    # Vibrato
    vib_cov, vib_rate, vib_ext = _vibrato(voiced_f0, sr)

    # Melody intervals
    if len(voiced_f0) >= 3:
        intervals = np.diff(_safe_st(voiced_f0))
        interval_mean_abs = float(np.mean(np.abs(intervals)))
        interval_std      = float(np.std(intervals))
        clipped = np.clip(intervals, -12.0, 12.0)
        int_hist, _ = np.histogram(clipped, bins=12, range=(-12.0, 12.0))
        int_hist = int_hist.astype(np.float32) / (int_hist.sum() + 1e-8)
    else:
        interval_mean_abs = interval_std = 0.0
        int_hist = np.zeros(12, dtype=np.float32)

    # Pitch class histogram (MIDI note mod 12)
    if len(voiced_f0) >= 2:
        midi_notes   = _safe_st(voiced_f0) + 69.0  # E6=MIDI 69
        pitch_classes = np.round(midi_notes).astype(int) % 12
        pc_hist, _ = np.histogram(pitch_classes, bins=12, range=(0, 12))
        pc_hist = pc_hist.astype(np.float32) / (pc_hist.sum() + 1e-8)
    else:
        pc_hist = np.zeros(12, dtype=np.float32)

    scalars = np.array([
        voiced_ratio,
        f0_mean_hz, f0_std_hz, f0_median_hz, f0_range_st, f0_skewness, f0_kurtosis,
        vib_cov, vib_rate, vib_ext,
        interval_mean_abs, interval_std,
    ], dtype=np.float32)

    feat = np.concatenate([scalars, int_hist, pc_hist])
    assert len(feat) == N_MELODIC_FEATURES
    return feat


def extract_melodic_batch(X_audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Extract melodic features for all clips.
    X_audio: (N, T) float32  →  returns (N, 36) float32
    """
    out = np.zeros((len(X_audio), N_MELODIC_FEATURES), dtype=np.float32)
    for i, y in enumerate(X_audio):
        try:
            out[i] = extract_melodic_single(y, sr)
        except Exception as exc:
            logger.warning(f"Melodic extraction failed for sample {i}: {exc}")
        if (i + 1) % 50 == 0:
            logger.info(f"Melodic features: {i + 1}/{len(X_audio)}")
    logger.info(f"Melodic extraction done: {out.shape}")
    return out
