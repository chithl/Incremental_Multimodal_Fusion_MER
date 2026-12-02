#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
98 - Smoke test of all 24 configurations on SYNTHETIC DATA.

Checks for all 24 configurations E1-E24 (`mer/e01_*.py` … `mer/e24_*.py`):
  - runs end to end, from loading the data to writing the result JSON, without errors;
  - the result JSON has the full number of folds;
  - (optional --determinism) runs twice, and every fold-level score is identical.

No model weights are downloaded: MERT, CLAP, music2vec, PANNs and Sentence-BERT are
replaced by small randomly initialized networks with the same interface (`smoke/fakes.py`).
CLAP still uses the REAL ClapFeatureExtractor. The scores are scientifically meaningless.

With --real, the same 24 configurations run instead on a SMALL SUBSET of the real dataset with the REAL
pretrained models (downloaded from Hugging Face on first use), 2 folds and 1-2 epochs. This checks that
loading the real files (audio, lyrics, MIDI, GloVe, checkpoints) and the real encoders works end to end;
its scores are not the paper's numbers either (full runs: `99_master_run.py`).

Run:
    uv run python 98_smoke_test.py                 # all 24 configurations
    uv run python 98_smoke_test.py --only E9 E23   # a few configurations
    uv run python 98_smoke_test.py --determinism E1 E11 E15
    python 98_smoke_test.py --real /tmp/mer_data   # real-data subset, real models (GPU, Internet)
Every configuration runs in its own subprocess. The report is written to
    <workdir>/smoke_report.json   (default workdir = the temporary directory of the operating system)
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MER = os.path.join(HERE, "mer")

# E -> (module, function, extra kwargs).
CONFIGS = {
    "E1": ("e01_handcrafted", "run_e01", {}),
    "E2": ("e02_handcrafted_melody", "run_e02", {}),
    "E3": ("e03_vggish", "run_e03", {}),
    "E4": ("e04_panns", "run_e04", {}),
    "E5": ("e05_mel_cnn", "run_e05", {}),
    "E6": ("e06_glove_lyrics", "run_e06", {"lyrics_dir": "@LYRICS"}),
    "E7": ("e07_decision_ensemble", "run_e07", {}),
    "E8": ("e08_feature_fusion", "run_e08", {}),
    "E9": ("e09_mert", "run_e09", {}),
    "E10": ("e10_mert_handcrafted", "run_e10", {}),
    "E11": ("e11_clap", "run_e11", {}),
    "E12": ("e12_clap_lora", "run_e12", {}),
    "E13": ("e13_mert_lora", "run_e13", {}),
    "E14": ("e14_mert_finetune", "run_e14", {}),
    "E15": ("e15_supcon", "run_e15", {}),
    "E16": ("e16_mert_clap", "run_e16", {}),
    "E17": ("e17_mert_clap_augmented", "run_e17", {}),
    "E18": ("e18_three_encoders", "run_e18", {}),
    "E19": ("e19_ovr_svmsmote", "run_e19", {}),
    "E20": ("e20_melody_mert_clap", "run_e20", {}),
    "E21": ("e21_audio_streams", "run_e21", {}),
    "E22": ("e22_audio_lyrics", "run_e22", {}),
    "E23": ("e23_audio_lyrics_melody", "run_e23", {}),
    "E24": ("e24_midi", "run_e24", {}),
}

N_PER_CLASS = 20      # 100 clips: enough for a stratified 15% split of the training portion of 2 folds
CLIP_SEC = 3.0        # short synthetic files; padded to the fake TARGET_DURATION when loaded
SMOKE_DURATION = 4    # [seconds] replaces TARGET_DURATION = 28 for speed
N_FOLDS = 2
REAL_N_PER_CLASS = 24  # --real: clips per cluster in the subset (120 clips)
REAL_N_MIDI = 14       # --real: of which, clips with a MIDI file (E24 only uses those)
EXTRA_FILES = ("glove.6B.100d.txt", "vggish_model.ckpt", "Cnn14_16k_mAP=0.438.pth")


def build_real_subset(src, dst, n_per_class=REAL_N_PER_CLASS, n_midi=REAL_N_MIDI):
    """Copies a stratified subset of the real data (Audio|Lyrics|MIDIs/Cluster k/<mood>/<id>.*) to dst.

    Per cluster: first up to n_midi clips that have a MIDI file (always including the two MIDI files that
    cannot be read, 009 and 097, when present), then clips with lyrics, and at least one clip without
    lyrics, so that every loading path of the full data is exercised. Deterministic (sorted ids)."""
    def index(mod, ext):
        out = {}
        for r, _, fs in os.walk(os.path.join(src, mod)):
            for f in fs:
                if f.lower().endswith(ext):
                    out[os.path.splitext(f)[0]] = os.path.relpath(os.path.join(r, f), os.path.join(src, mod))
        return out

    audio, lyrics, midi = index("Audio", ".mp3"), index("Lyrics", ".txt"), index("MIDIs", ".mid")
    if not audio:
        raise SystemExit("no .mp3 under %s/Audio: arrange the data with 01_prepare_data.py first" % src)
    by_cluster = {}
    for stem, rel in audio.items():
        by_cluster.setdefault(rel.split(os.sep)[0], []).append(stem)
    chosen = []
    for cl in sorted(by_cluster):
        stems = sorted(by_cluster[cl])
        pick = [s for s in stems if s in ("009", "097") and s in midi]
        pick += [s for s in stems if s in midi and s not in pick][:max(0, n_midi - len(pick))]
        pick += [s for s in stems if s not in lyrics and s not in pick][:1]
        pick += [s for s in stems if s in lyrics and s not in pick][:max(0, n_per_class - len(pick))]
        pick += [s for s in stems if s not in pick][:max(0, n_per_class - len(pick))]
        chosen += pick
    n = {"Audio": 0, "Lyrics": 0, "MIDIs": 0}
    for stem in chosen:
        for mod, idx in (("Audio", audio), ("Lyrics", lyrics), ("MIDIs", midi)):
            if stem in idx:
                d = os.path.join(dst, mod, idx[stem])
                os.makedirs(os.path.dirname(d), exist_ok=True)
                shutil.copy2(os.path.join(src, mod, idx[stem]), d)
                n[mod] += 1
    for f in EXTRA_FILES:  # large shared files: linked, not copied
        if os.path.isfile(os.path.join(src, f)) and not os.path.exists(os.path.join(dst, f)):
            os.symlink(os.path.abspath(os.path.join(src, f)), os.path.join(dst, f))
    print("Real-data subset in %s: %d clips, %d lyrics, %d MIDI (%d clusters); linked: %s"
          % (dst, n["Audio"], n["Lyrics"], n["MIDIs"], len(by_cluster),
             [f for f in EXTRA_FILES if os.path.exists(os.path.join(dst, f))]), flush=True)


# ----------------------------------------------------------------------------- synthetic data
def build_fake_dataset(root):
    """data/Audio|Lyrics|MIDIs/Cluster k/<mood>/<stem>.* + fake GloVe. Deterministic."""
    import numpy as np
    import soundfile as sf
    import pretty_midi

    rng = np.random.default_rng(42)
    sr = 22050
    words = ["love", "night", "dance", "cry", "rain", "sun", "fire", "heart", "dream", "alone",
             "happy", "sad", "fear", "calm", "run", "home", "light", "dark", "free", "time"]
    stem = 0
    # The mood directory names must be the REAL names of the MIREX-like dataset: E24 looks up audio through the table
    # feature_extraction.midi_features._SUBCAT_TO_CLUSTER.
    moods = {1: "Boisterous", 2: "Cheerful", 3: "Autumnal", 4: "Campy", 5: "Fiery"}
    for k in range(1, 6):
        mood = moods[k]
        for sub in ("Audio", "Lyrics", "MIDIs"):
            os.makedirs(os.path.join(root, sub, "Cluster %d" % k, mood), exist_ok=True)
        for j in range(N_PER_CLASS):
            stem += 1
            s = "%03d" % stem
            t = np.arange(int(CLIP_SEC * sr)) / sr
            f0 = 110.0 * (k + 1) * (1 + 0.05 * j)
            amp = 0.2 + 0.02 * j
            wav = amp * np.sin(2 * np.pi * f0 * t) + 0.02 * rng.standard_normal(len(t))
            sf.write(os.path.join(root, "Audio", "Cluster %d" % k, mood, s + ".mp3"),
                     wav.astype(np.float32), sr)  # mp3 as in the real data
            if j < N_PER_CLASS - 1:  # lyrics missing for 1 clip per cluster
                txt = " ".join(rng.choice(words, size=60))
                with open(os.path.join(root, "Lyrics", "Cluster %d" % k, mood, s + ".txt"), "w") as fh:
                    fh.write(txt)
            if j < N_PER_CLASS - 2:  # MIDI missing for 2 clips per cluster
                pm = pretty_midi.PrettyMIDI()
                inst = pretty_midi.Instrument(program=0)
                for n in range(8):
                    inst.notes.append(pretty_midi.Note(80, 50 + k * 3 + n % 5, n * 0.3, n * 0.3 + 0.25))
                pm.instruments.append(inst)
                pm.write(os.path.join(root, "MIDIs", "Cluster %d" % k, mood, s + ".mid"))
    with open(os.path.join(root, "glove.6B.100d.txt"), "w") as fh:
        for w in words:
            fh.write(w + " " + " ".join("%.4f" % v for v in rng.standard_normal(100)) + "\n")


# ----------------------------------------------------------------------------- subprocess
def child(code, workdir, real=False):
    """Runs ONE configuration in the current process (called through --child)."""
    data = os.path.join(workdir, "data_real" if real else "data")
    os.environ["MER_RESULTS_DIR"] = os.path.join(workdir, "results", code)
    os.environ["MER_CHECKPOINT_DIR"] = os.path.join(workdir, "checkpoints", code)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    sys.path.insert(0, MER)
    sys.path.insert(0, HERE)
    os.chdir(MER)

    import configs.config as cfg
    cfg.DATA_DIR = data
    cfg.AUDIO_DIR = os.path.join(data, "Audio")
    cfg.LYRICS_DIR = os.path.join(data, "Lyrics")
    cfg.MIDI_DIR = os.path.join(data, "MIDIs")
    cfg.GLOVE_PATH = os.path.join(data, "glove.6B.100d.txt")
    if not real:  # real data keep the 28-s clips of the paper
        cfg.TARGET_DURATION = SMOKE_DURATION
        cfg.TARGET_LENGTH = cfg.SAMPLE_RATE * SMOKE_DURATION
    cfg.EPOCHS = 2
    cfg.EARLY_STOPPING_PATIENCE = 1
    cfg.REDUCE_LR_PATIENCE = 1
    cfg.BATCH_SIZE = 8
    cfg.N_FOLDS = N_FOLDS
    for name, val in [("SUPCON_PRETRAIN_EPOCHS", 2), ("SUPCON_FINETUNE_EPOCHS", 2), ("MERT_EPOCHS", 2),
                      ("MERT_LORA_EPOCHS", 1), ("MERT_BATCH_SIZE", 4)]:
        if hasattr(cfg, name):
            setattr(cfg, name, val)

    if not real:
        from smoke import fakes
        fakes.install()

    import importlib
    mod_name, fn_name, extra = CONFIGS[code]
    mod = importlib.import_module(mod_name)
    # local constants of each script (not read from config)
    for name, val in [("MAX_EPOCHS", 1), ("PATIENCE", 1), ("EPOCHS_FINETUNE", 1)]:
        if hasattr(mod, name):
            setattr(mod, name, val)
    kw = {k: (cfg.LYRICS_DIR if v == "@LYRICS" else v) for k, v in extra.items()}
    fn = getattr(mod, fn_name)
    import inspect
    params = inspect.signature(fn).parameters
    if "audio_dir" in params:
        kw["audio_dir"] = cfg.AUDIO_DIR
    if "n_folds" in params:
        kw["n_folds"] = N_FOLDS
    if "n_repeats" in params:
        kw["n_repeats"] = 1
    if "max_epochs" in params:
        kw["max_epochs"] = 1
    fn(**kw)


# ----------------------------------------------------------------------------- result check
def read_results(workdir, code):
    files = sorted(glob.glob(os.path.join(workdir, "results", code, "**", "*_results_*.json"),
                             recursive=True))
    if not files:
        return None, "no *_results_*.json file"
    with open(files[-1], encoding="utf-8") as fh:
        obj = json.load(fh)
    models = {k: v for k, v in obj.items() if isinstance(v, dict) and "fold_f1_weighted" in v}
    if not models:
        return None, "the JSON has no submodel"
    bad = [k for k, v in models.items() if len(v["fold_f1_weighted"]) != N_FOLDS]
    if bad:
        return None, "wrong number of folds in %s" % bad
    return {k: v["fold_f1_weighted"] for k, v in models.items()}, "ok"


def run_one(code, workdir, tag="", real=False):
    out_dir = os.path.join(workdir, "results", code)
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.rmtree(os.path.join(workdir, "checkpoints", code), ignore_errors=True)
    log = os.path.join(workdir, "logs", "%s%s.log" % (code, tag))
    os.makedirs(os.path.dirname(log), exist_ok=True)
    t0 = time.time()
    with open(log, "w") as fh:
        rc = subprocess.call([sys.executable, os.path.abspath(__file__), "--child", code,
                              "--workdir", workdir] + (["--real", "child"] if real else []),
                             stdout=fh, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if rc != 0:
        return {"ok": False, "why": "exit %d, see %s" % (rc, log), "sec": round(dt, 1)}
    folds, why = read_results(workdir, code)
    return {"ok": folds is not None, "why": why, "sec": round(dt, 1), "folds": folds, "log": log}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--determinism", nargs="*", default=None,
                    help="configurations run twice and compared fold by fold")
    ap.add_argument("--workdir", default=os.path.join(tempfile.gettempdir(), "mer_smoke"))
    ap.add_argument("--child", default=None)
    ap.add_argument("--real", default=None, metavar="DATA_DIR",
                    help="run on a subset of the real data in DATA_DIR (arranged by 01_prepare_data.py), "
                         "with the real pretrained models")
    a = ap.parse_args()
    real = a.real is not None

    if a.child:
        child(a.child, a.workdir, real=real)
        return 0

    os.makedirs(a.workdir, exist_ok=True)
    if real:
        if not os.path.isdir(os.path.join(a.workdir, "data_real", "Audio")):
            build_real_subset(a.real, os.path.join(a.workdir, "data_real"))
    elif not os.path.isdir(os.path.join(a.workdir, "data", "Audio")):
        print("Building synthetic data in %s ..." % a.workdir, flush=True)
        build_fake_dataset(os.path.join(a.workdir, "data"))

    report = {}
    codes = a.only or list(CONFIGS)
    if a.determinism is not None:
        codes = a.determinism or list(CONFIGS)
    for i, code in enumerate(codes, 1):
        print("[%2d/%d] %-4s ..." % (i, len(codes), code), end=" ", flush=True)
        r = run_one(code, a.workdir, real=real)
        if r["ok"] and a.determinism is not None:
            r2 = run_one(code, a.workdir, tag="_run2", real=real)
            same = r2["ok"] and r2["folds"] == r["folds"]
            r["determinism"] = "identical" if same else "DIFFERENT: %s / %s" % (r["folds"], r2.get("folds"))
            r["ok"] = r["ok"] and same
        report[code] = {k: v for k, v in r.items() if k != "folds"}
        if r.get("folds"):
            report[code]["submodels"] = sorted(r["folds"])
        print("OK" if r["ok"] else "ERROR", "(%.0fs)" % r["sec"], "" if r["ok"] else r["why"],
              r.get("determinism", ""), flush=True)

    report_name = "real_quick_report.json" if real else "smoke_report.json"
    with open(os.path.join(a.workdir, report_name), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    n_ok = sum(v["ok"] for v in report.values())
    print("\n%d/%d configurations passed the %s. Report: %s"
          % (n_ok, len(report), "real-data quick test" if real else "smoke test",
             os.path.join(a.workdir, report_name)))
    return 0 if n_ok == len(report) else 1


if __name__ == "__main__":
    sys.exit(main())
