"""
Melodic Feature Extraction — HPSS+yin (used in the paper), basic-pitch optional.

The paper uses the HPSS+yin path: harmonic-percussive source separation isolates the
melodic component, then yin pitch tracking gives the f0 contour. It is forced by default
(MER_FORCE_HPSS_YIN=1) so that a re-run never switches method because basic-pitch happens
to be installed. Setting MER_FORCE_HPSS_YIN=0 enables basic-pitch (Spotify, ICASSP 2022),
a neural polyphonic pitch detector, which the paper does not use.

Both code paths return exactly N_BASICPITCH_FEATURES = 58 features so the
downstream SVM always receives a consistent input.

Feature groups (58-d total):
  Group 1 — Basic pitch/note count  (5-d)
  Group 2 — Pitch distribution      (8-d)
  Group 3 — Duration / segment stats(6-d)
  Group 4 — Pitch intervals         (6-d)
  Group 5 — Pitch class histogram  (12-d)
  Group 6 — Amplitude / energy      (4-d)
  Group 7 — Polyphony               (3-d)
  Group 8 — Pitch bends / vibrato   (5-d)
  Group 9 — Contour / salience      (9-d)

Install: pip install basic-pitch   (requires Python ≤3.11 as of basic-pitch 0.4)
Fallback: uses librosa only (always available on Kaggle).
"""

import os
import tempfile
import numpy as np
import logging
import librosa

logger = logging.getLogger(__name__)

N_BASICPITCH_FEATURES = 58

# ── Check basic-pitch availability once at import time ──────────────────────
# The paper uses the HPSS+yin path. HPSS+yin is forced so that a re-run never silently changes
# method when basic-pitch happens to be installed.
# To use basic-pitch instead, set MER_FORCE_HPSS_YIN=0.
_FORCE_HPSS = os.environ.get("MER_FORCE_HPSS_YIN", "1") == "1"
try:
    if _FORCE_HPSS:
        raise ImportError("MER_FORCE_HPSS_YIN=1")
    from basic_pitch.inference import predict as _bp_predict
    from basic_pitch import ICASSP_2022_MODEL_PATH as _BP_MODEL_PATH
    _BASICPITCH_AVAILABLE = True
    logger.info("basic-pitch available — using neural polyphonic pitch extractor")
except ImportError:
    _BASICPITCH_AVAILABLE = False
    if _FORCE_HPSS:
        logger.info("Melodic extractor: HPSS+yin (the method of the paper; MER_FORCE_HPSS_YIN=1)")
    else:
        logger.warning(
            "MER_FORCE_HPSS_YIN=0 but basic-pitch is not installed — using HPSS+yin. "
            "Install with: pip install basic-pitch"
        )

# basic-pitch parameters
_ONSET_THRESHOLD = 0.5
_FRAME_THRESHOLD = 0.3
_MIN_NOTE_LEN_MS = 58
_MELODIA_TRICK   = True
_MULTI_BENDS     = True

# HPSS fallback parameters
_HPSS_MARGIN   = 3.0
_YIN_FMIN      = librosa.note_to_hz("C2")   # ~65 Hz
_YIN_FMAX      = librosa.note_to_hz("C7")   # ~2093 Hz
_VIBRATO_LO_HZ = 4.0
_VIBRATO_HI_HZ = 9.0


def _zero_features() -> np.ndarray:
    return np.zeros(N_BASICPITCH_FEATURES, dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════════════
#  PATH A — basic-pitch (primary, Python ≤3.11)
# ═══════════════════════════════════════════════════════════════════════════

def _compute_polyphony(note_events, total_duration, resolution=0.01):
    if len(note_events) == 0:
        return 0.0, 0, 0.0
    n_frames = max(int(total_duration / resolution) + 1, 1)
    grid = np.zeros(n_frames, dtype=np.int32)
    for ev in note_events:
        s = int(ev[0] / resolution)
        e = min(int(ev[1] / resolution), n_frames - 1)
        if s <= e:
            grid[s : e + 1] += 1
    active = grid[grid > 0]
    if len(active) == 0:
        return 0.0, 0, 0.0
    return float(active.mean()), int(active.max()), float((grid > 1).mean())


def _basicpitch_features(wav: np.ndarray, sr: int) -> np.ndarray:
    """Extract 58-d features via basic-pitch (requires basic-pitch installed)."""
    import soundfile as sf
    from scipy import stats as sp_stats

    total_duration = len(wav) / sr
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        sf.write(tmp_path, wav.astype(np.float32), sr)
        model_output, _midi, note_events = _bp_predict(
            tmp_path, _BP_MODEL_PATH,
            onset_threshold=_ONSET_THRESHOLD,
            frame_threshold=_FRAME_THRESHOLD,
            minimum_note_length=_MIN_NOTE_LEN_MS,
            melodia_trick=_MELODIA_TRICK,
            multiple_pitch_bends=_MULTI_BENDS,
        )
    except Exception as exc:
        logger.debug(f"basic-pitch inference error: {exc}")
        return _zero_features()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    if not note_events:
        return _zero_features()

    starts  = np.array([e[0] for e in note_events], dtype=np.float32)
    ends    = np.array([e[1] for e in note_events], dtype=np.float32)
    pitches = np.array([e[2] for e in note_events], dtype=np.float32)
    amps    = np.array([e[3] for e in note_events], dtype=np.float32)
    bends_raw = [e[4] for e in note_events]
    durations = ends - starts

    feats = []

    # Group 1 (5): basic note stats
    feats += [
        float(len(note_events)),
        float(len(note_events)) / max(total_duration, 1e-8),
        float(pitches.mean()),
        float(pitches.std()) if len(pitches) > 1 else 0.0,
        float(pitches.max() - pitches.min()),
    ]

    # Group 2 (8): pitch distribution
    feats += [
        float(pitches.min()), float(pitches.max()), float(np.median(pitches)),
        float(sp_stats.skew(pitches))     if len(pitches) > 2 else 0.0,
        float(sp_stats.kurtosis(pitches)) if len(pitches) > 2 else 0.0,
        float((pitches < 48).mean()),
        float(((pitches >= 48) & (pitches <= 72)).mean()),
        float((pitches > 72).mean()),
    ]

    # Group 3 (6): duration statistics
    feats += [
        float(durations.mean()),
        float(durations.std())    if len(durations) > 1 else 0.0,
        float(durations.min()), float(durations.max()),
        float(np.median(durations)),
        float(durations.max() - durations.min()),
    ]

    # Group 4 (6): pitch intervals
    if len(pitches) > 1:
        ivs = np.diff(pitches)
        feats += [
            float(np.abs(ivs).mean()),
            float(np.abs(ivs).std()) if len(ivs) > 1 else 0.0,
            float(np.abs(ivs).max()),
            float(ivs.mean()),
            float((ivs > 0).mean()),
            float((np.abs(ivs) <= 2).mean()),
        ]
    else:
        feats += [0.0] * 6

    # Group 5 (12): pitch class histogram
    pcs = pitches.astype(int) % 12
    hist = np.zeros(12, dtype=np.float32)
    for pc in pcs:
        hist[pc] += 1.0
    hist /= hist.sum() + 1e-8
    feats.extend(hist.tolist())

    # Group 6 (4): amplitude statistics
    feats += [
        float(amps.mean()),
        float(amps.std()) if len(amps) > 1 else 0.0,
        float(amps.min()), float(amps.max()),
    ]

    # Group 7 (3): polyphony
    mp, xp, pr = _compute_polyphony(note_events, total_duration)
    feats += [mp, float(xp), pr]

    # Group 8 (5): pitch bends / vibrato
    valid_bends = [b for b in bends_raw if b is not None and len(b) > 0]
    if valid_bends:
        flat = np.array([abs(v) for bl in valid_bends for v in bl], dtype=np.float32)
        bend_ranges = [float(max(b) - min(b)) for b in valid_bends if len(b) > 1]
        feats += [
            float(len(valid_bends)) / len(note_events),
            float(flat.mean()),
            float(flat.std()) if len(flat) > 1 else 0.0,
            float(flat.max()),
            float(np.mean(bend_ranges)) if bend_ranges else 0.0,
        ]
    else:
        feats += [0.0] * 5

    # Group 9 (9): contour salience
    contour = model_output.get("contour", None)
    if contour is not None and contour.size > 0:
        c = np.asarray(contour, dtype=np.float32)
        bins   = np.arange(c.shape[1], dtype=np.float32)
        c_sum  = c.sum(axis=1, keepdims=True) + 1e-8
        centers = (c * bins).sum(axis=1) / c_sum.squeeze()
        n_bins = c.shape[1]
        eps = 1e-8
        p   = c / (c.sum(axis=1, keepdims=True) + eps)
        feats += [
            float(c.mean()), float(c.std()),
            float((c.max(axis=1) > 0.1).mean()),
            float((c > 0.1).sum(axis=1).mean()),
            float(c.mean(axis=1).std()),
            float(centers.mean() / n_bins),
            float(centers.std()  / n_bins),
            float(c.sum(axis=0).argmax() / n_bins),
            float(-(p * np.log(p + eps)).sum(axis=1).mean()),
        ]
    else:
        feats += [0.0] * 9

    result = np.nan_to_num(np.array(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if len(result) != N_BASICPITCH_FEATURES:
        logger.error(f"basic-pitch path: expected {N_BASICPITCH_FEATURES}, got {len(result)}")
        return _zero_features()
    return result


# ═══════════════════════════════════════════════════════════════════════════
#  PATH B — HPSS + yin fallback (Python 3.12+, always available)
# ═══════════════════════════════════════════════════════════════════════════

def _hpss_yin_features(wav: np.ndarray, sr: int) -> np.ndarray:
    """
    Extract 58-d melodic features via HPSS + yin (librosa-only fallback).
    HPSS separates the harmonic component (dominant pitches) from drums/transients,
    then yin gives a cleaner f0 contour than raw pyin on polyphonic audio.
    Feature layout mirrors the basic-pitch path so downstream models receive
    the same 58-d input regardless of which path was used.
    """
    from scipy import stats as sp_stats

    total_duration = len(wav) / sr

    # ── Harmonic separation ────────────────────────────────────
    try:
        y_harm, _ = librosa.effects.hpss(wav, margin=_HPSS_MARGIN)
    except Exception:
        y_harm = wav.copy()

    # ── Pitch contour via yin ──────────────────────────────────
    # librosa.yin always returns an f0 within [fmin, fmax] (no unvoiced frames), so the
    # "voiced" statistics below are computed over every frame.
    try:
        f0 = librosa.yin(
            y_harm, fmin=_YIN_FMIN, fmax=_YIN_FMAX, sr=sr,
            hop_length=512, frame_length=2048,
        ).astype(np.float32)
    except Exception:
        return _zero_features()

    voiced_mask = f0 > 0.0
    if voiced_mask.sum() < 3:
        return _zero_features()

    f0_voiced = f0[voiced_mask]
    midi_voiced = librosa.hz_to_midi(f0_voiced.clip(1.0))

    # RMS energy per frame (harmonic component)
    rms = librosa.feature.rms(y=y_harm, hop_length=512)[0].astype(np.float32)
    # Align rms to f0 length
    min_len = min(len(f0), len(rms))
    f0_tr  = f0[:min_len]
    rms_tr = rms[:min_len]
    voiced_tr = f0_tr > 0.0

    feats = []

    # Group 1 (5): voiced-frame count and basic pitch stats
    n_voiced   = float(voiced_mask.sum())
    voiced_ratio = n_voiced / max(len(f0), 1)
    feats += [
        n_voiced,
        float(len(f0)) / max(total_duration, 1e-8),   # frame density
        float(midi_voiced.mean()),
        float(midi_voiced.std())    if len(midi_voiced) > 1 else 0.0,
        float(midi_voiced.max() - midi_voiced.min()),
    ]

    # Group 2 (8): pitch distribution
    feats += [
        float(midi_voiced.min()), float(midi_voiced.max()),
        float(np.median(midi_voiced)),
        float(sp_stats.skew(midi_voiced))     if len(midi_voiced) > 2 else 0.0,
        float(sp_stats.kurtosis(midi_voiced)) if len(midi_voiced) > 2 else 0.0,
        float((midi_voiced < 48).mean()),
        float(((midi_voiced >= 48) & (midi_voiced <= 72)).mean()),
        float((midi_voiced > 72).mean()),
    ]

    # Group 3 (6): voiced segment duration stats (note-like segments)
    # Find contiguous voiced runs as pseudo-note durations
    hop_s = 512 / sr
    changes  = np.diff(voiced_tr.astype(int))
    starts_i = np.where(changes == 1)[0] + 1
    ends_i   = np.where(changes == -1)[0] + 1
    if voiced_tr[0]:
        starts_i = np.concatenate([[0], starts_i])
    if voiced_tr[-1]:
        ends_i = np.concatenate([ends_i, [len(voiced_tr)]])
    min_segs = min(len(starts_i), len(ends_i))
    if min_segs > 0:
        seg_durs = (ends_i[:min_segs] - starts_i[:min_segs]) * hop_s
        feats += [
            float(seg_durs.mean()),
            float(seg_durs.std())    if len(seg_durs) > 1 else 0.0,
            float(seg_durs.min()), float(seg_durs.max()),
            float(np.median(seg_durs)),
            float(seg_durs.max() - seg_durs.min()),
        ]
    else:
        feats += [0.0] * 6

    # Group 4 (6): pitch intervals (consecutive voiced frames)
    if len(midi_voiced) > 1:
        ivs = np.diff(midi_voiced)
        feats += [
            float(np.abs(ivs).mean()),
            float(np.abs(ivs).std()) if len(ivs) > 1 else 0.0,
            float(np.abs(ivs).max()),
            float(ivs.mean()),
            float((ivs > 0).mean()),
            float((np.abs(ivs) <= 2).mean()),
        ]
    else:
        feats += [0.0] * 6

    # Group 5 (12): pitch class histogram from f0 frames
    pcs = midi_voiced.astype(int) % 12
    hist = np.zeros(12, dtype=np.float32)
    for pc in pcs:
        hist[pc] += 1.0
    hist /= hist.sum() + 1e-8
    feats.extend(hist.tolist())

    # Group 6 (4): harmonic RMS energy statistics
    rms_voiced = rms_tr[voiced_tr] if voiced_tr.any() else rms_tr
    feats += [
        float(rms_voiced.mean()),
        float(rms_voiced.std())    if len(rms_voiced) > 1 else 0.0,
        float(rms_voiced.min()), float(rms_voiced.max()),
    ]

    # Group 7 (3): polyphony proxy — HPSS gives only melody so set to zeros
    # (this group will be zero for the fallback path)
    feats += [0.0, 0.0, 0.0]

    # Group 8 (5): vibrato features from f0 contour
    # Detect vibrato as periodic f0 fluctuation in 4–9 Hz band
    if len(f0_voiced) > 16:
        diffs = np.diff(f0_voiced)
        # STFT of f0 differences to find periodicity
        n_fft  = min(64, len(diffs))
        hop    = max(1, n_fft // 4)
        try:
            D = librosa.stft(diffs.astype(np.float32), n_fft=n_fft, hop_length=hop)
            freqs = librosa.fft_frequencies(sr=1.0 / (512 / sr), n_fft=n_fft)
            vib_mask = (freqs >= _VIBRATO_LO_HZ) & (freqs <= _VIBRATO_HI_HZ)
            vib_energy = np.abs(D[vib_mask]).mean(axis=0) if vib_mask.any() else np.zeros(D.shape[1])
            vib_cov = float((vib_energy > vib_energy.mean()).mean())
            vib_mean = float(vib_energy.mean())
            vib_std  = float(vib_energy.std())
            vib_max  = float(vib_energy.max())
            vib_rng  = float(vib_energy.max() - vib_energy.min())
        except Exception:
            vib_cov = vib_mean = vib_std = vib_max = vib_rng = 0.0
    else:
        vib_cov = vib_mean = vib_std = vib_max = vib_rng = 0.0

    feats += [vib_cov, vib_mean, vib_std, vib_max, vib_rng]

    # Group 9 (9): f0 contour temporal dynamics (mirrors contour salience group)
    # Use per-frame voiced confidence proxy and temporal statistics
    voiced_float = voiced_tr.astype(np.float32)
    feats += [
        float(voiced_ratio),                            # mean "salience"
        float(voiced_float.std()),                      # std
        float(voiced_ratio),                            # active frame ratio (=voiced_ratio)
        float(voiced_tr.sum() / max(len(voiced_tr), 1)),  # mean active bins proxy
        float(np.diff(f0_voiced).std()) if len(f0_voiced) > 1 else 0.0,  # temporal variability
        float(midi_voiced.mean() / 127.0),              # normalized pitch center
        float(midi_voiced.std()  / 127.0),              # normalized pitch spread
        float(np.argmax(hist)),                         # dominant pitch class (0–11)
        float(-np.sum(hist * np.log(hist + 1e-8))),     # pitch class entropy
    ]

    result = np.nan_to_num(np.array(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if len(result) != N_BASICPITCH_FEATURES:
        logger.error(f"HPSS+yin path: expected {N_BASICPITCH_FEATURES}, got {len(result)}")
        return _zero_features()
    return result


# ═══════════════════════════════════════════════════════════════════════════
#  Public API
# ═══════════════════════════════════════════════════════════════════════════

def extract_basicpitch_single(wav: np.ndarray, sr: int = 22050) -> np.ndarray:
    """
    Extract 58-d melodic features from a waveform.
    Uses basic-pitch if available, otherwise HPSS+yin.
    """
    if _BASICPITCH_AVAILABLE:
        return _basicpitch_features(wav, sr)
    return _hpss_yin_features(wav, sr)


def extract_basicpitch_batch(X_audio: np.ndarray, sr: int = 22050) -> np.ndarray:
    """
    Extract 58-d melodic features for all clips. Returns (N, 58) float32.
    Reports which extraction path is used and logs zero-vector count.
    """
    path = "basic-pitch" if _BASICPITCH_AVAILABLE else "HPSS+yin"
    n = len(X_audio)
    out = np.zeros((n, N_BASICPITCH_FEATURES), dtype=np.float32)
    n_zero = 0
    for i, wav in enumerate(X_audio):
        feat = extract_basicpitch_single(wav, sr)
        out[i] = feat
        if feat.sum() == 0:
            n_zero += 1
        if (i + 1) % 50 == 0:
            logger.info(
                f"  melodic [{path}]: {i+1}/{n} | zero-vectors so far: {n_zero}"
            )
    logger.info(
        f"  melodic [{path}] batch done: {n} clips | "
        f"zero-vector: {n_zero}/{n} ({100*n_zero/n:.1f}%)"
    )
    return out
