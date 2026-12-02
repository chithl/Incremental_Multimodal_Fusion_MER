#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
20 - Robustness experiments on the extracted features (`10_extract_features.py`), SVMs only, on CPU.

Three experiments, with the same pairs that answer RQ1-RQ3 in the paper:
    seeds  repeats the whole 5×5 protocol with 5 fold-partition seeds: 42, 0, 1, 2, 3
                    → do the conclusions hold when the fold partition changes?
    nested  searches C and gamma by a 3-fold CV NESTED in the training portion of every outer
                    fold (GridSearchCV, Weighted F1 criterion) → do the conclusions depend on
                    the fixed C = 5? The grid contains the main configuration (C = 5, gamma = "scale").
                    The search scores Weighted F1 with SVC.predict (no Platt, for speed); the final
                    model is refitted with the decision rule of E21/E23 (RQ1: argmax of Platt posteriors).
    norms  removes the RMS filter: all 903 clips (RQ1) and the 764 clips with lyrics (RQ2, RQ3)
                    → does the energy filter change the conclusions?

Models (defined exactly as in E21 and E23):
    audio-only population (RQ1, as E21: SVM with Platt probabilities, prediction = argmax of the probabilities)
        SVM_MERT       MERT 1024-d
        SVM_CLAP       CLAP 512-d (only to build ENSEMBLE_2WAY)
        SVM_CONCAT     MERT ⊕ CLAP 1536-d
        ENSEMBLE_2WAY  mean of the probabilities of SVM_MERT and SVM_CLAP
    population with lyrics (RQ2, RQ3, as E23: SVM predicts directly)
        SVM_AUDIO      MERT ⊕ CLAP
        EARLY_FUSION   MERT ⊕ CLAP ⊕ Sentence-BERT
        FULL_FUSION    MERT ⊕ CLAP ⊕ Sentence-BERT ⊕ HPSS+yin melody
Every matrix is standardized with a StandardScaler fitted on the training portion of each fold.

Pairs: RQ1a CONCAT−MERT · RQ1b ENSEMBLE_2WAY−MERT · RQ2 EARLY−AUDIO · RQ3 FULL−EARLY,
tested with the Nadeau-Bengio corrected paired t-test + 95% CI, as in the Statistical Analysis of the paper.

Output: <out>/<experiment>/  fold_scores.json (per-fold scores, predicted labels, selected parameters)
                             summary.json, summary.md (table of the RQ pairs)
      figures/  Δ per seed, distribution of the selected parameters
Resumable: every (experiment, seed, population, model) is stored as one file in <out>/<experiment>/_cache/.

Run:
    python 20_robustness.py --features /kaggle/input/<dataset>/features --out /kaggle/working/robustness
    uv run python 20_robustness.py --smoke
"""
import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np
from scipy import stats

SEEDS = [42, 0, 1, 2, 3]
C_GRID = [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100]
GAMMA_MULT = [0.25, 0.5, 1, 2, 4]   # × gamma "scale" = 1/(d·Var(X_train)); factor 1 uses the string "scale" of the main configuration
PAIRS = [("RQ1a", "AO", "SVM_CONCAT", "SVM_MERT"),
         ("RQ1b", "AO", "ENSEMBLE_2WAY", "SVM_MERT"),
         ("RQ2", "LY", "EARLY_FUSION", "SVM_AUDIO"),
         ("RQ3", "LY", "FULL_FUSION", "EARLY_FUSION")]
AO_MODELS = ["SVM_MERT", "SVM_CLAP", "SVM_CONCAT", "ENSEMBLE_2WAY"]
LY_MODELS = ["SVM_AUDIO", "EARLY_FUSION", "FULL_FUSION"]


class Progress:
    """One line updated in place, at most once per second; prints milestone lines when not a TTY."""

    def __init__(self, total, label):
        self.total, self.label, self.done, self.t0, self.last = total, label, 0, time.time(), 0.0
        self.tty = sys.stdout.isatty()

    def step(self, note=""):
        self.done += 1
        now = time.time()
        if now - self.last < 1.0 and self.done < self.total:
            return
        self.last = now
        el = now - self.t0
        eta = el / self.done * (self.total - self.done)
        msg = "%s %d/%d (%.0f%%) | %.0fs, ~%.0fs left %s" % (
            self.label, self.done, self.total, 100.0 * self.done / self.total, el, eta, note)
        if self.tty:
            print("\r" + msg[:150].ljust(150), end="", flush=True)
            if self.done == self.total:
                print()
        elif self.done == self.total or self.done % max(1, self.total // 20) == 0:
            print(msg, flush=True)


def nb_test(a, b, k):
    """paired t-test + Nadeau-Bengio correction, variance factor 1/J + n_test/n_train = 1/J + 1/(k - 1)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    corr = 1.0 / n + 1.0 / (k - 1)
    sd2 = d.var(ddof=1)
    t_nb = d.mean() / np.sqrt(sd2 * corr) if sd2 > 0 else np.inf * np.sign(d.mean() or 1)
    p_nb = float(2 * stats.t.sf(abs(t_nb), n - 1))
    half = float(stats.t.ppf(0.975, n - 1)) * np.sqrt(sd2 * corr)
    t_raw = d.mean() / np.sqrt(sd2 / n) if sd2 > 0 else np.inf
    return {"delta_pp": d.mean() * 100, "ci_lo": (d.mean() - half) * 100, "ci_hi": (d.mean() + half) * 100,
            "p_nb": p_nb, "p_raw": float(2 * stats.t.sf(abs(t_raw), n - 1)), "n_folds": n}


def load_features(fdir):
    with open(os.path.join(fdir, "meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    F = {k: np.load(os.path.join(fdir, k + ".npy")) for k in ("X_mert", "X_clap", "X_bert", "X_melodic")}
    y = np.asarray(meta["labels"])
    kept = np.asarray(meta["kept_rms"], bool)
    lyr = np.asarray(meta["has_lyrics"], bool)
    return F, y, kept, lyr, meta


def build_pops(F, y, kept, lyr, rms_filter):
    base = kept if rms_filter else np.ones_like(kept)
    ao = np.where(base)[0]
    ly = np.where(base & lyr)[0]
    M, C, B, Mel = F["X_mert"], F["X_clap"], F["X_bert"], F["X_melodic"]
    return {
        "AO": (ao, y[ao], {"SVM_MERT": M[ao], "SVM_CLAP": C[ao],
                           "SVM_CONCAT": np.hstack([M[ao], C[ao]])}),
        "LY": (ly, y[ly], {"SVM_AUDIO": np.hstack([M[ly], C[ly]]),
                           "EARLY_FUSION": np.hstack([M[ly], C[ly], B[ly]]),
                           "FULL_FUSION": np.hstack([M[ly], C[ly], B[ly], Mel[ly]])}),
    }


def fit_predict(X, y, tr, te, proba, nested, seed, fold, inner_folds, n_jobs):
    """Returns (predictions or probabilities on te, parameters used)."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    sc = StandardScaler()
    Xtr, Xte = sc.fit_transform(X[tr]), sc.transform(X[te])
    params = {"C": 5.0, "gamma": "scale"}
    if nested:
        # gamma "scale" of scikit-learn = 1/(d·Var(X)) computed on the fitted data. Factor 1 uses
        # the string "scale" itself, so the main configuration (C = 5, gamma = "scale") is always
        # in the grid; the other factors multiply the "scale" value of the outer training portion.
        g_scale = 1.0 / (X.shape[1] * Xtr.var())
        grid = {"C": C_GRID, "gamma": [("scale" if m == 1 else m * g_scale) for m in GAMMA_MULT]}
        gs = GridSearchCV(SVC(kernel="rbf", class_weight="balanced", random_state=42), grid,
                          scoring="f1_weighted",
                          cv=StratifiedKFold(inner_folds, shuffle=True, random_state=seed + 1000 + fold),
                          n_jobs=n_jobs, refit=False)
        gs.fit(Xtr, y[tr])
        g = gs.best_params_["gamma"]
        params = {"C": float(gs.best_params_["C"]), "gamma": g if g == "scale" else float(g),
                  "gamma_mult": 1.0 if g == "scale" else float(g / g_scale),
                  "inner_f1w": float(gs.best_score_)}
    clf = SVC(kernel="rbf", C=params["C"], gamma=params["gamma"], class_weight="balanced",
              probability=proba, random_state=42)
    clf.fit(Xtr, y[tr])
    return (clf.predict_proba(Xte) if proba else clf.predict(Xte)), params


def fold_metrics(y_true, y_pred):
    from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
    return {"f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(5))).tolist()}


def run_pop(pop_name, pop, seed, exp, a, cache_dir):
    from sklearn.model_selection import RepeatedStratifiedKFold
    idx, y, mats = pop
    cache = os.path.join(cache_dir, "%s_seed%d_%s.json" % (exp, seed, pop_name))
    if os.path.isfile(cache):
        with open(cache) as fh:
            return json.load(fh)
    nested = exp == "nested"
    splits = list(RepeatedStratifiedKFold(n_splits=a.n_folds, n_repeats=a.n_repeats,
                                          random_state=seed).split(idx, y))
    models = AO_MODELS if pop_name == "AO" else LY_MODELS
    out = {m: {"folds": [], "params": [], "y_pred": []} for m in models}
    prog = Progress(len(splits), "%s seed=%d %s (n=%d)" % (exp, seed, pop_name, len(idx)))
    for fold, (tr, te) in enumerate(splits):
        if pop_name == "AO":
            probs = {}
            for m in ("SVM_MERT", "SVM_CLAP", "SVM_CONCAT"):
                probs[m], prm = fit_predict(mats[m], y, tr, te, True, nested, seed, fold, a.inner_folds, a.n_jobs)
                out[m]["params"].append(prm)
            probs["ENSEMBLE_2WAY"] = (probs["SVM_MERT"] + probs["SVM_CLAP"]) / 2.0
            out["ENSEMBLE_2WAY"]["params"].append({"from": ["SVM_MERT", "SVM_CLAP"]})
            for m in AO_MODELS:
                yp = probs[m].argmax(axis=1)
                out[m]["folds"].append(fold_metrics(y[te], yp))
                out[m]["y_pred"].append(yp.tolist())
        else:
            for m in LY_MODELS:
                yp, prm = fit_predict(mats[m], y, tr, te, False, nested, seed, fold, a.inner_folds, a.n_jobs)
                out[m]["folds"].append(fold_metrics(y[te], yp))
                out[m]["params"].append(prm)
                out[m]["y_pred"].append(np.asarray(yp).tolist())
        prog.step()
    res = {"exp": exp, "seed": seed, "population": pop_name, "n": int(len(idx)),
           "class_distribution": np.bincount(y, minlength=5).tolist(),
           "test_idx": [te.tolist() for _, te in splits], "models": out}
    with open(cache, "w") as fh:
        json.dump(res, fh)
    return res


def summarize(exp, runs, k):
    rows = []
    for run_seed in sorted({r["seed"] for r in runs}, key=SEEDS.index if exp == "seeds" else int):
        by = {r["population"]: r for r in runs if r["seed"] == run_seed}
        for name, pop, A, B in PAIRS:
            ma, mb = by[pop]["models"][A]["folds"], by[pop]["models"][B]["folds"]
            for metric in ("f1_weighted", "f1_macro"):
                t = nb_test([f[metric] for f in ma], [f[metric] for f in mb], k)
                rows.append(dict(exp=exp, seed=run_seed, pair=name, A=A, B=B, n=by[pop]["n"], metric=metric,
                                 mean_A=100 * np.mean([f[metric] for f in ma]),
                                 mean_B=100 * np.mean([f[metric] for f in mb]), **t))
    return rows


def write_md(path, exp, rows, runs):
    L = ["# Robustness experiment `%s`" % exp, "",
         "> Generated by `20_robustness.py`. Do not edit by hand.", "",
         "| seed | pair | n | A | B | F1 A | F1 B | Δ (pp) | 95% CI | p_NB | p ordinary |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["metric"] != "f1_weighted":
            continue
        L.append("| %d | %s | %d | `%s` | `%s` | %.2f | %.2f | %+.2f | [%+.2f; %+.2f] | %.3g | %.3g |" % (
            r["seed"], r["pair"], r["n"], r["A"], r["B"], r["mean_A"], r["mean_B"], r["delta_pp"],
            r["ci_lo"], r["ci_hi"], r["p_nb"], r["p_raw"]))
    L += ["", "Same table for Macro F1:", "", "| seed | pair | Δ (pp) | 95% CI | p_NB |", "|---|---|---|---|---|"]
    for r in rows:
        if r["metric"] == "f1_macro":
            L.append("| %d | %s | %+.2f | [%+.2f; %+.2f] | %.3g |" % (
                r["seed"], r["pair"], r["delta_pp"], r["ci_lo"], r["ci_hi"], r["p_nb"]))
    if exp == "nested":
        L += ["", "## Selected parameters (number of folds)", ""]
        for r in runs:
            for m, v in r["models"].items():
                ps = [p for p in v["params"] if "C" in p]
                if not ps:
                    continue
                cnt = {}
                for p in ps:
                    key = "C=%g, γ=%g×scale" % (p["C"], p["gamma_mult"])
                    cnt[key] = cnt.get(key, 0) + 1
                top = sorted(cnt.items(), key=lambda x: -x[1])[:4]
                L.append("- `%s` (%s): %s" % (m, r["population"], "; ".join("%s ×%d" % t for t in top)))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def plot(out_dir, exp, rows):
    """Plot everything: Δ ± CI of every RQ pair per seed, for Weighted and Macro F1."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    for metric in ("f1_weighted", "f1_macro"):
        rr = [r for r in rows if r["metric"] == metric]
        fig, ax = plt.subplots(figsize=(7, 3.6))
        names = [p[0] for p in PAIRS]
        seeds = sorted({r["seed"] for r in rr}, key=lambda s: SEEDS.index(s) if s in SEEDS else s)
        w = 0.8 / max(1, len(seeds))
        for j, s in enumerate(seeds):
            pts = [next(r for r in rr if r["seed"] == s and r["pair"] == nm) for nm in names]
            x = np.arange(len(names)) + (j - (len(seeds) - 1) / 2) * w
            ax.errorbar(x, [p["delta_pp"] for p in pts],
                        yerr=[[p["delta_pp"] - p["ci_lo"] for p in pts], [p["ci_hi"] - p["delta_pp"] for p in pts]],
                        fmt="o", capsize=3, label="seed %d" % s)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_ylabel("Δ %s (pp), 95%% CI (NB)" % metric)
        ax.set_title("%s: Δ of the RQ comparisons" % exp)
        if len(seeds) > 1:
            ax.legend(fontsize=7, ncol=len(seeds))
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "%s_delta_%s.png" % (exp, metric)), dpi=150)
        plt.close(fig)


def _versions():
    import importlib
    return {n: getattr(importlib.import_module(n), "__version__", None) for n in ("numpy", "scipy", "sklearn")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--exp", nargs="+", default=["seeds", "nested", "norms"],
                    choices=["seeds", "nested", "norms"])
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--n_repeats", type=int, default=5)
    ap.add_argument("--inner_folds", type=int, default=3)
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workdir", default=os.path.join(tempfile.gettempdir(), "mer_smoke"))
    a = ap.parse_args()
    if a.smoke:
        a.features = a.features or os.path.join(a.workdir, "features")
        a.out = a.out or os.path.join(a.workdir, "robustness")
        a.n_folds, a.n_repeats, a.inner_folds = 2, 1, 2
        global SEEDS, C_GRID, GAMMA_MULT
        SEEDS, C_GRID, GAMMA_MULT = [42, 0], [1, 5], [0.5, 1]  # both gamma branches: numeric and "scale"
    if not a.features or not a.out:
        ap.error("--features and --out are required (or --smoke)")
    F, y, kept, lyr, meta = load_features(a.features)
    print("Features: n = %d | kept_rms = %d | with lyrics = %d | melodic = %s | smoke = %s"
          % (len(y), kept.sum(), lyr.sum(), meta.get("melodic"), meta.get("smoke")), flush=True)
    os.makedirs(a.out, exist_ok=True)
    all_rows = []
    for exp in a.exp:
        exp_dir = os.path.join(a.out, exp)
        cache_dir = os.path.join(exp_dir, "_cache")
        os.makedirs(cache_dir, exist_ok=True)
        pops = build_pops(F, y, kept, lyr, rms_filter=(exp != "norms"))
        seeds = SEEDS if exp == "seeds" else [42]
        runs = [run_pop(pn, pops[pn], s, exp, a, cache_dir) for s in seeds for pn in ("AO", "LY")]
        rows = summarize(exp, runs, a.n_folds)
        all_rows += rows
        with open(os.path.join(exp_dir, "fold_scores.json"), "w") as fh:
            json.dump(runs, fh)
        with open(os.path.join(exp_dir, "summary.json"), "w") as fh:
            json.dump(rows, fh, indent=1)
        write_md(os.path.join(exp_dir, "summary.md"), exp, rows, runs)
        plot(exp_dir, exp, rows)
        print("→ %s/summary.md" % exp_dir, flush=True)
    with open(os.path.join(a.out, "config.json"), "w") as fh:
        json.dump({"features": a.features, "exp": a.exp, "n_folds": a.n_folds, "n_repeats": a.n_repeats,
                   "inner_folds": a.inner_folds, "seeds": SEEDS, "C_grid": C_GRID, "gamma_mult": GAMMA_MULT,
                   "library_versions": _versions(),
                   "features_meta": {k: v for k, v in meta.items() if k not in ("stems", "labels", "kept_rms", "has_lyrics")}},
                  fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
