#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10 - Extracts every frozen feature ONCE for the robustness experiments.

Why: the robustness experiments (`20_robustness.py`) only refit SVMs
many times (several fold-partition seeds, nested hyperparameter search, no RMS filter). With the features
extracted once, that part runs on a CPU, without a GPU.

Extracts on ALL 903 clips (no RMS filter) and stores the mask `kept_rms` to rebuild exactly
the populations of the paper:
    857 = kept_rms              (audio-only, RQ1)
    732 = kept_rms ∩ has_lyrics (RQ2, RQ3)
    903 / 764 = no RMS filter      (experiment without the energy filter)

Features (same extraction functions as E21/E22/E23):
    X_mert    (n, 1024)  MERT-v1-330M, mean over 25 layers     feature_extraction.mert_extractor
    X_clap    (n, 512)   CLAP larger_clap_general, DETERMINISTIC  feature_extraction.clap_extractor
    X_melodic (n, 58)    HPSS + yin                           feature_extraction.basicpitch_features
    X_bert    (n, 768)   Sentence-BERT all-mpnet-base-v2, only rows with has_lyrics (other rows = 0)

CLAP reproducibility check: extracts CLAP TWICE independently (reloading the model), compares element by element,
writes `clap_determinism.json`.

Output in <out>/:
    X_mert.npy X_clap.npy X_melodic.npy X_bert.npy
    meta.json            stems, labels (0..4), kept_rms, has_lyrics, model sources, timing
    clap_determinism.json
    progress.log         progress milestones (one line per step)

Run:
    Kaggle (GPU):  python 10_extract_features.py --out /kaggle/working/features
    Smoke-test:    uv run python 10_extract_features.py --smoke
Resumable: a step whose .npy file already has the right number of rows is skipped.
"""
import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# Kaggle package mer_project/ keeps the code flat (no mer/ subdirectory) next to this script
MER = os.path.join(HERE, "mer") if os.path.isdir(os.path.join(HERE, "mer")) else HERE


def _log(out, msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    with open(os.path.join(out, "progress.log"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true", help="synthetic data + fake models")
    ap.add_argument("--skip_clap_check", action="store_true")
    ap.add_argument("--workdir", default=os.path.join(tempfile.gettempdir(), "mer_smoke"),
                    help="only with --smoke: where to put the synthetic data (shared with 98_smoke_test.py)")
    a = ap.parse_args()

    sys.path.insert(0, MER)
    sys.path.insert(0, HERE)
    os.chdir(MER)
    import configs.config as cfg

    if a.smoke:
        import importlib.util
        spec = importlib.util.spec_from_file_location("smk", os.path.join(HERE, "98_smoke_test.py"))
        smk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(smk)
        work = a.workdir
        data = os.path.join(work, "data")
        if not os.path.isdir(os.path.join(data, "Audio")):
            smk.build_fake_dataset(data)
        cfg.AUDIO_DIR, cfg.LYRICS_DIR = os.path.join(data, "Audio"), os.path.join(data, "Lyrics")
        cfg.TARGET_DURATION = smk.SMOKE_DURATION
        cfg.TARGET_LENGTH = cfg.SAMPLE_RATE * smk.SMOKE_DURATION
        from smoke import fakes
        fakes.install()
        out = a.out or os.path.join(work, "features")
    else:
        out = a.out or os.path.join(cfg.RESULTS_DIR, "features")
    os.makedirs(out, exist_ok=True)

    from utils.repro import set_global_seed
    from utils.data_loader import load_audio_dataset
    from preprocessing.audio_preprocessing import filter_dataset_by_quality
    from e22_audio_lyrics import _build_lyrics_map, _match_lyrics, extract_bert_embeddings
    import feature_extraction.mert_extractor as me
    import feature_extraction.clap_extractor as ce
    from feature_extraction.basicpitch_features import extract_basicpitch_batch, _BASICPITCH_AVAILABLE

    set_global_seed(cfg.RANDOM_SEED)
    _log(out, "Loading audio from %s (NO RMS filter, clips are only flagged)" % cfg.AUDIO_DIR)
    paths, labels = load_audio_dataset(cfg.AUDIO_DIR)[:2]
    paths, labels, report, X_audio = filter_dataset_by_quality(paths, labels, return_audio=True,
                                                               rms_filter=False)
    low = {r["file"] for r in report if str(r.get("reason", "")).startswith("low_rms")}
    other = [r for r in report if not str(r.get("reason", "")).startswith("low_rms")]
    if other:
        _log(out, "⚠️ %d clips removed at step 1 (unreadable / low sample rate): %s" % (len(other), other[:3]))
    stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    y = np.asarray(labels, dtype=int)
    y = y - 1 if y.min() == 1 else y
    kept = np.array([p not in low for p in paths])
    lyr_map = _build_lyrics_map(cfg.LYRICS_DIR)
    m_idx, texts = _match_lyrics(paths, lyr_map)
    has_lyr = np.zeros(len(paths), dtype=bool)
    has_lyr[m_idx] = True
    n = len(paths)
    _log(out, "n = %d | kept after RMS = %d | with lyrics = %d | with lyrics ∩ kept = %d"
         % (n, kept.sum(), has_lyr.sum(), (kept & has_lyr).sum()))

    def _step(name, fn, rows):
        path = os.path.join(out, name + ".npy")
        if os.path.isfile(path):
            arr = np.load(path)
            if arr.shape[0] == rows:
                _log(out, "%s: already present %s, skipped" % (name, arr.shape))
                return arr
        t0 = time.time()
        arr = fn()
        np.save(path, arr)
        _log(out, "%s: done %s in %.1f min" % (name, arr.shape, (time.time() - t0) / 60))
        return arr

    _step("X_melodic", lambda: extract_basicpitch_batch(X_audio, sr=cfg.SAMPLE_RATE), n)
    _step("X_mert", lambda: me.extract_mert_batch(X_audio, sr=cfg.SAMPLE_RATE, layer=cfg.MERT_LAYER,
                                                  batch_size=cfg.MERT_BATCH_SIZE), n)
    me.release_mert()
    X_clap = _step("X_clap", lambda: ce.extract_clap_batch(X_audio, sr=cfg.SAMPLE_RATE), n)

    def _bert():
        full = np.zeros((n, 768), dtype=np.float32)
        emb, _ = extract_bert_embeddings(texts)
        full[np.asarray(m_idx)] = emb
        return full
    _step("X_bert", _bert, n)

    # ---- CLAP reproducibility check: reload the model, extract a second time, compare element by element
    chk_path = os.path.join(out, "clap_determinism.json")
    if not a.skip_clap_check and not os.path.isfile(chk_path):
        ce.release_clap()
        np.random.seed(2026)  # global state clearly different from the first pass
        t0 = time.time()
        X2 = ce.extract_clap_batch(X_audio, sr=cfg.SAMPLE_RATE, batch_size=8)
        d = np.abs(X2 - X_clap)
        res = {"n_clips": int(n), "identical_clips": int((d.max(axis=1) == 0).sum()),
               "max_abs_diff": float(d.max()), "batch_size_run1": 16, "batch_size_run2": 8,
               "minutes": round((time.time() - t0) / 60, 1)}
        with open(chk_path, "w") as fh:
            json.dump(res, fh, indent=1)
        _log(out, "CLAP check: %d/%d clips identical, maximum difference %.2e" % (
            res["identical_clips"], n, res["max_abs_diff"]))
    ce.release_clap()

    meta = {"stems": stems, "labels": y.tolist(), "kept_rms": kept.tolist(),
            "has_lyrics": has_lyr.tolist(),
            "random_seed": cfg.RANDOM_SEED, "mert": cfg.MERT_SOURCE, "mert_layer": str(cfg.MERT_LAYER),
            "clap": cfg.CLAP_SOURCE, "bert": cfg.BERT_SOURCE,
            "melodic": "basic-pitch" if _BASICPITCH_AVAILABLE else "HPSS+yin",
            "target_duration_sec": cfg.TARGET_DURATION, "smoke": bool(a.smoke)}
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False)
    _log(out, "Done. Feature directory: %s" % out)


if __name__ == "__main__":
    main()
