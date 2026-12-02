"""
MIDI Symbolic Feature Extraction (E24).

Extracts 60-d features from .mid files using pretty_midi.
Designed to replicate and extend the MIDI feature space used by
Panda et al. CMMR'2013, who achieved 61.1% F-measure on 193 clips
with a multi-modal setup (audio + lyrics + MIDI).

Feature groups (60-d total):
  Group 1 — Tempo / time structure   (6-d)
  Group 2 — Pitch statistics         (8-d)
  Group 3 — Note duration            (5-d)
  Group 4 — Melodic intervals        (5-d)
  Group 5 — Pitch class histogram   (12-d)
  Group 6 — Velocity / dynamics      (5-d)
  Group 7 — Polyphony                (5-d)
  Group 8 — Harmony                  (6-d)
  Group 9 — Rhythm / articulation    (8-d)

Install: pip install pretty_midi
"""

import numpy as np
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

N_MIDI_FEATURES = 60

# Subcategory → cluster (emotion class, 1-indexed) mapping
# Derived from Audio/ directory structure
_SUBCAT_TO_CLUSTER = {
    # Cluster 1 — Dynamic
    "Boisterous": 1, "Confident": 1, "Passionate": 1, "Rousing": 1, "Rowdy": 1,
    # Cluster 2 — Happy
    "Amiable-good natured": 2, "Cheerful": 2, "Fun": 2, "Rollicking": 2, "Sweet": 2,
    # Cluster 3 — Sad
    "Autumnal": 3, "Bittersweet": 3, "Brooding": 3, "Literate": 3,
    "Poignant": 3, "Wistful": 3,
    # Cluster 4 — Relaxing
    "Campy": 4, "Humorous": 4, "Silly": 4, "whimsical": 4, "Witty": 4, "Wry": 4,
    # Cluster 5 — Anxious
    "Agressive": 5, "Fiery": 5, "Intense": 5, "Tense - Anxious": 5,
    "Visceral": 5, "Volatile": 5,
}


def _zero() -> np.ndarray:
    return np.zeros(N_MIDI_FEATURES, dtype=np.float32)


def _safe(x, default=0.0):
    v = float(x)
    return default if (np.isnan(v) or np.isinf(v)) else v


def extract_midi_features(midi_path: str) -> np.ndarray:
    """
    Extract 60-d feature vector from a MIDI file.
    Returns zero vector on any error.
    """
    try:
        import pretty_midi
    except ImportError:
        logger.error("pretty_midi not installed. Run: pip install pretty_midi")
        return _zero()

    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
    except Exception as exc:
        logger.warning(f"Cannot parse MIDI {midi_path}: {exc}")
        return _zero()

    # Collect all notes across all instruments
    notes = [n for inst in pm.instruments
             if not inst.is_drum
             for n in inst.notes]

    if len(notes) < 3:
        return _zero()

    pitches   = np.array([n.pitch    for n in notes], dtype=np.float32)
    starts    = np.array([n.start    for n in notes], dtype=np.float32)
    ends      = np.array([n.end      for n in notes], dtype=np.float32)
    velocities = np.array([n.velocity for n in notes], dtype=np.float32)
    durations  = ends - starts

    total_dur = float(pm.get_end_time())
    if total_dur < 0.5:
        return _zero()

    from scipy import stats as sp_stats

    feats = []

    # ── Group 1: Tempo / time structure (6-d) ──────────────────
    try:
        tempo_times, tempos = pm.get_tempo_changes()
        mean_tempo = _safe(tempos.mean()) if len(tempos) else 120.0
        std_tempo  = _safe(tempos.std())  if len(tempos) > 1 else 0.0
        n_tempo_ch = float(max(len(tempos) - 1, 0))
    except Exception:
        mean_tempo, std_tempo, n_tempo_ch = 120.0, 0.0, 0.0

    note_density  = _safe(len(notes) / total_dur)            # notes/sec
    onset_density = _safe(len(np.unique(starts.round(2))) / total_dur)
    feats += [mean_tempo, std_tempo, n_tempo_ch, total_dur, note_density, onset_density]

    # ── Group 2: Pitch statistics (8-d) ────────────────────────
    feats += [
        _safe(pitches.mean()),
        _safe(pitches.std()) if len(pitches) > 1 else 0.0,
        _safe(pitches.min()),
        _safe(pitches.max()),
        _safe(float(pitches.max() - pitches.min())),
        _safe(float(np.median(pitches))),
        _safe(sp_stats.skew(pitches))     if len(pitches) > 2 else 0.0,
        _safe(sp_stats.kurtosis(pitches)) if len(pitches) > 2 else 0.0,
    ]

    # ── Group 3: Note duration (5-d) ───────────────────────────
    feats += [
        _safe(durations.mean()),
        _safe(durations.std()) if len(durations) > 1 else 0.0,
        _safe(durations.min()),
        _safe(durations.max()),
        _safe(float(np.median(durations))),
    ]

    # ── Group 4: Melodic intervals (5-d) ───────────────────────
    # Sort by onset to get melodic sequence
    order  = np.argsort(starts)
    p_seq  = pitches[order]
    if len(p_seq) > 1:
        ivs = np.diff(p_seq.astype(float))
        feats += [
            _safe(np.abs(ivs).mean()),
            _safe(np.abs(ivs).std()) if len(ivs) > 1 else 0.0,
            _safe(float(np.abs(ivs).max())),
            _safe(float((ivs > 0).mean())),           # fraction ascending
            _safe(float((np.abs(ivs) <= 2).mean())),  # fraction stepwise
        ]
    else:
        feats += [0.0] * 5

    # ── Group 5: Pitch class histogram (12-d) ──────────────────
    pcs  = pitches.astype(int) % 12
    hist = np.zeros(12, dtype=np.float32)
    for pc in pcs:
        hist[pc] += 1.0
    hist /= hist.sum() + 1e-8
    feats.extend(hist.tolist())

    # ── Group 6: Velocity / dynamics (5-d) ─────────────────────
    feats += [
        _safe(velocities.mean()),
        _safe(velocities.std()) if len(velocities) > 1 else 0.0,
        _safe(velocities.min()),
        _safe(velocities.max()),
        _safe(float(velocities.max() - velocities.min())),
    ]

    # ── Group 7: Polyphony (5-d) ────────────────────────────────
    # Count simultaneously active notes at regular time grid
    resolution = 0.05  # 50 ms
    n_frames   = max(int(total_dur / resolution) + 1, 1)
    poly_grid  = np.zeros(n_frames, dtype=np.int32)
    for s, e in zip(starts, ends):
        fi = int(s / resolution)
        fe = min(int(e / resolution), n_frames - 1)
        if fi <= fe:
            poly_grid[fi : fe + 1] += 1
    active = poly_grid[poly_grid > 0]
    if len(active) > 0:
        feats += [
            _safe(float(active.mean())),
            _safe(float(active.max())),
            _safe(float(active.std())) if len(active) > 1 else 0.0,
            _safe(float(len(active) / n_frames)),         # active frame ratio
            _safe(float((poly_grid > 1).sum() / n_frames)),  # polyphony rate
        ]
    else:
        feats += [0.0] * 5

    # ── Group 8: Harmony (6-d) ──────────────────────────────────
    # Simple key/mode estimation from chroma histogram
    chroma = hist.copy()
    # Major profile (Krumhansl-Schmuckler weights, simplified)
    major_p = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                         2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float32)
    minor_p = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                         2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float32)
    major_p /= major_p.sum()
    minor_p /= minor_p.sum()

    best_major = max(float(np.correlate(np.roll(chroma, k), major_p)[0])
                     for k in range(12))
    best_minor = max(float(np.correlate(np.roll(chroma, k), minor_p)[0])
                     for k in range(12))
    mode_score = _safe(best_major - best_minor)   # >0 → major tendency

    # Chroma entropy
    eps = 1e-8
    chroma_entropy = _safe(float(-np.sum(chroma * np.log(chroma + eps))))

    # Interval class ratios: perfect 5th (7 st), major 3rd (4 st), tritone (6 st)
    if len(p_seq) > 1:
        abs_ivs = np.abs(np.diff(p_seq.astype(float))) % 12
        fifth_ratio  = _safe(float((abs_ivs == 7).mean()))
        third_ratio  = _safe(float((abs_ivs == 4).mean()))
        tritone_ratio = _safe(float((abs_ivs == 6).mean()))
    else:
        fifth_ratio = third_ratio = tritone_ratio = 0.0

    pitch_range_oct = _safe(float(pitches.max() - pitches.min()) / 12.0)

    feats += [mode_score, best_major, best_minor,
              chroma_entropy, fifth_ratio + third_ratio, tritone_ratio]

    # ── Group 9: Rhythm / articulation (8-d) ───────────────────
    # Inter-onset intervals
    onsets_sorted = np.sort(starts)
    if len(onsets_sorted) > 1:
        iois = np.diff(onsets_sorted)
        ioi_mean = _safe(iois.mean())
        ioi_std  = _safe(iois.std()) if len(iois) > 1 else 0.0
        # Rhythmic regularity: low CV = regular pulse
        ioi_cv   = _safe(iois.std() / (iois.mean() + 1e-8))
        # IOI entropy (quantized to 50ms bins)
        ioi_bins = np.clip((iois / 0.05).astype(int), 0, 99)
        ioi_hist, _ = np.histogram(ioi_bins, bins=20, range=(0, 100))
        ioi_p = ioi_hist / (ioi_hist.sum() + 1e-8)
        ioi_entropy = _safe(float(-np.sum(ioi_p * np.log(ioi_p + eps))))
    else:
        ioi_mean = ioi_std = ioi_cv = ioi_entropy = 0.0

    # Silence ratio (fraction of time with no active note)
    silence_ratio = _safe(float((poly_grid == 0).sum() / n_frames))

    # Articulation: ratio of sounding time to total onset-to-onset time
    total_sounding = float(durations.sum())
    articulation   = _safe(total_sounding / max(total_dur, 1e-8))

    # Note density variation: std of per-beat note counts
    beat_dur = 60.0 / max(mean_tempo, 1.0)
    n_beats  = max(int(total_dur / beat_dur), 1)
    beat_counts = np.zeros(n_beats, dtype=np.float32)
    for s in starts:
        bi = min(int(s / beat_dur), n_beats - 1)
        beat_counts[bi] += 1.0
    density_var = _safe(float(beat_counts.std()))

    feats += [ioi_mean, ioi_std, ioi_cv, ioi_entropy,
              silence_ratio, articulation, density_var, pitch_range_oct]

    result = np.nan_to_num(
        np.array(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    if len(result) != N_MIDI_FEATURES:
        logger.error(f"Expected {N_MIDI_FEATURES} features, got {len(result)}: {midi_path}")
        return _zero()
    return result


def load_midi_dataset(midi_dir: str):
    """
    Walk midi_dir for .mid files, supporting two layouts:
      Flat  : midi_dir/{subcat}/*.mid
      Nested: midi_dir/Cluster N/{subcat}/*.mid   (Kaggle dataset structure)

    Returns
    -------
    midi_paths : list[str]
    labels     : list[int]   1-indexed cluster (1..5)
    stem_keys  : list[str]   "{subcat}/{stem}" for cross-modal matching
    """
    midi_paths, labels, stem_keys = [], [], []
    midi_dir = Path(midi_dir)

    def _add_subcat(subcat_dir: Path) -> None:
        subcat  = subcat_dir.name
        cluster = _SUBCAT_TO_CLUSTER.get(subcat)
        if cluster is None:
            logger.warning(f"Unknown subcategory in MIDIs: {subcat!r} — skipping")
            return
        for f in sorted(subcat_dir.glob("*.mid")):
            midi_paths.append(str(f))
            labels.append(cluster)
            stem_keys.append(f"{subcat}/{f.stem}")   # e.g. "Boisterous/004"

    for top in sorted(midi_dir.iterdir()):
        if not top.is_dir():
            continue
        if top.name.lower().startswith("cluster"):
            # Nested layout: MIDIs/Cluster N/subcat/*.mid
            for sub in sorted(top.iterdir()):
                if sub.is_dir():
                    _add_subcat(sub)
        else:
            # Flat layout: MIDIs/subcat/*.mid
            _add_subcat(top)

    logger.info(f"MIDI dataset: {len(midi_paths)} files | "
                f"dist={dict(sorted({l: labels.count(l) for l in set(labels)}.items()))}")
    return midi_paths, labels, stem_keys


def extract_midi_batch(midi_paths: list) -> np.ndarray:
    """
    Extract 60-d features for all MIDI files. Returns (N, 60) float32.
    """
    n   = len(midi_paths)
    out = np.zeros((n, N_MIDI_FEATURES), dtype=np.float32)
    n_zero = 0
    for i, path in enumerate(midi_paths):
        feat = extract_midi_features(path)
        out[i] = feat
        if feat.sum() == 0:
            n_zero += 1
        if (i + 1) % 20 == 0 or (i + 1) == n:
            logger.info(f"  MIDI features: {i+1}/{n} | zero-vectors: {n_zero}")
    if n > 0:
        logger.info(f"  MIDI batch done: {n} files | zero-vector: {n_zero}/{n} "
                    f"({100*n_zero/n:.1f}%)")
    else:
        logger.warning("  MIDI batch called with empty list — returning empty array")
    return out
