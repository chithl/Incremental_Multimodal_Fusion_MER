#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
99 - Runs every experiment of the paper by session GROUP, with resume and a run log.

Each group fits one Kaggle GPU session (≤ 12 hours, times estimated on a Kaggle GPU).
A configuration that already has a result JSON with all folds in --out is skipped.

    G1  ~8 h   10_extract_features (features for the robustness experiments) + every SVM configuration
               on frozen features: E21 E22 E23 E24 E16 E17 E18 E19 E20 E9 E10 E11 E2
               ⇒ enough for RQ1-RQ3
    G2  ~9 h   Keras heads on earlier-generation features: E1 E3 E4 E6 E7 E8 (runs on a machine with a small GPU)
    G3  ~9 h   E5 (Mel + 4 CNN heads, with FoldCache: when time runs out, run again to resume)
    G4  ~8 h   E12 (CLAP + LoRA), E14 (MERT-95M fine-tune)
    G5  ~10 h  E13 (MERT + LoRA, 5 folds, with FoldCache)
    G6  ~8 h   E15 (SupCon, 5 folds) run TWICE independently to check reproducibility
    G7  CPU    20_robustness (seeds, nested, norms) on the features of G1

Run:
    python 99_master_run.py --group G1 --out /kaggle/working/results
    python 99_master_run.py --only E23 E22 --out ...
    python 99_master_run.py --list
Run log: <out>/run_log.csv (one line per configuration: start, end, status, result directory).
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# Supports both the tree with a mer/ subdirectory and the flat layout (mer/ unpacked next to this script)
MER = os.path.join(HERE, "mer") if os.path.isdir(os.path.join(HERE, "mer")) else HERE

# E -> (module, function, n_repeats). E13, E15: a single 5-fold pass (GPU cost).
RUN = {
    "E1": ("e01_handcrafted", "run_e01", 5), "E2": ("e02_handcrafted_melody", "run_e02", 5),
    "E3": ("e03_vggish", "run_e03", 5), "E4": ("e04_panns", "run_e04", 5),
    "E5": ("e05_mel_cnn", "run_e05", 5), "E6": ("e06_glove_lyrics", "run_e06", 5),
    "E7": ("e07_decision_ensemble", "run_e07", 5), "E8": ("e08_feature_fusion", "run_e08", 5),
    "E9": ("e09_mert", "run_e09", 5), "E10": ("e10_mert_handcrafted", "run_e10", 5),
    "E11": ("e11_clap", "run_e11", 5), "E12": ("e12_clap_lora", "run_e12", 5),
    "E13": ("e13_mert_lora", "run_e13", 1), "E14": ("e14_mert_finetune", "run_e14", 5),
    "E15": ("e15_supcon", "run_e15", 1), "E16": ("e16_mert_clap", "run_e16", 5),
    "E17": ("e17_mert_clap_augmented", "run_e17", 5), "E18": ("e18_three_encoders", "run_e18", 5),
    "E19": ("e19_ovr_svmsmote", "run_e19", 5), "E20": ("e20_melody_mert_clap", "run_e20", 5),
    "E21": ("e21_audio_streams", "run_e21", 5), "E22": ("e22_audio_lyrics", "run_e22", 5),
    "E23": ("e23_audio_lyrics_melody", "run_e23", 5), "E24": ("e24_midi", "run_e24", 5),
}
GROUPS = {
    "G1": ["FEATURES", "E21", "E22", "E23", "E24", "E16", "E17", "E18", "E19", "E20", "E9", "E10", "E11", "E2"],
    "G2": ["E1", "E3", "E4", "E6", "E7", "E8"],
    "G3": ["E5"],
    "G4": ["E12", "E14"],
    "G5": ["E13"],
    "G6": ["E15", "E15#2"],
    "G7": ["SUPP"],
}


def done(out, key):
    """Is there already a result JSON with all folds?"""
    code = key.split("#")[0]
    need = 5 * RUN[code][2]
    for f in glob.glob(os.path.join(out, key.replace("#", "_run"), "**", "*_results_*.json"), recursive=True):
        try:
            o = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        ms = [v for v in o.values() if isinstance(v, dict) and "fold_f1_weighted" in v]
        if ms and all(len(v["fold_f1_weighted"]) == need for v in ms):
            return f
    return None


def child(key, out):
    code = key.split("#")[0]
    os.environ["MER_RESULTS_DIR"] = os.path.join(out, key.replace("#", "_run"))
    # second run of E15: separate fold cache so that the folds of the first run are NOT reloaded (must be set BEFORE loading config)
    os.environ["MER_CHECKPOINT_DIR"] = os.path.join(out, "_checkpoints_run2" if "#" in key else "_checkpoints")
    sys.path.insert(0, MER)
    os.chdir(MER)
    import importlib
    import inspect
    import configs.config as cfg
    mod_name, fn_name, n_rep = RUN[code]
    fn = getattr(importlib.import_module(mod_name), fn_name)
    p = inspect.signature(fn).parameters
    kw = {}
    if "audio_dir" in p:
        kw["audio_dir"] = cfg.AUDIO_DIR
    if "lyrics_dir" in p:
        kw["lyrics_dir"] = cfg.LYRICS_DIR
    if "n_folds" in p:
        kw["n_folds"] = 5
    if "n_repeats" in p:
        kw["n_repeats"] = n_rep
    fn(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", nargs="*", default=[])
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--out", default=os.path.join(HERE, "results", "runs"))
    ap.add_argument("--features_out", default=None, help="default <out>/features")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--child", default=None)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if a.child:
        child(a.child, out)
        return 0
    if a.list:
        for g, ks in GROUPS.items():
            print(g, " ".join(ks))
        return 0
    keys = [k for g in a.group for k in GROUPS[g]] + a.only
    if not keys:
        ap.error("--group or --only is required")
    os.makedirs(out, exist_ok=True)
    feat = a.features_out or os.path.join(out, "features")
    log_path = os.path.join(out, "run_log.csv")
    new = not os.path.isfile(log_path)
    for i, key in enumerate(keys, 1):
        t0 = time.time()
        if key == "FEATURES":
            cmd = [sys.executable, os.path.join(HERE, "10_extract_features.py"), "--out", feat]
            res_dir, skip = feat, os.path.isfile(os.path.join(feat, "meta.json"))
        elif key == "SUPP":
            cmd = [sys.executable, os.path.join(HERE, "20_robustness.py"), "--features", feat,
                   "--out", os.path.join(out, "robustness")]
            res_dir, skip = os.path.join(out, "robustness"), False  # resumes by itself through _cache
        else:
            f = done(out, key)
            res_dir, skip = (os.path.dirname(f) if f else os.path.join(out, key.replace("#", "_run"))), bool(f)
            cmd = [sys.executable, os.path.abspath(__file__), "--child", key, "--out", out]
        if skip:
            print("[%d/%d] %s: already done, skipped (%s)" % (i, len(keys), key, res_dir), flush=True)
            continue
        print("[%d/%d] %s: start %s" % (i, len(keys), key, time.strftime("%H:%M:%S")), flush=True)
        rc = subprocess.call(cmd)
        status = "ok" if rc == 0 and (key in ("FEATURES", "SUPP") or done(out, key)) else "ERROR (exit %d)" % rc
        dt = (time.time() - t0) / 60
        print("[%d/%d] %s: %s after %.1f min" % (i, len(keys), key, status, dt), flush=True)
        with open(log_path, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["config", "start", "minutes", "status", "result_dir"])
                new = False
            w.writerow([key, time.strftime("%Y-%m-%d %H:%M", time.localtime(t0)), "%.1f" % dt, status, res_dir])
    return 0


if __name__ == "__main__":
    sys.exit(main())
