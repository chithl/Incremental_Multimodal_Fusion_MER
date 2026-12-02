#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
30 - Statistical analysis: every table, test and figure of the paper, recomputed from the result files.

Reads (all written by 99_master_run.py):
    <runs>/<E>/**/*_results_*.json     per-fold scores of E1-E24 (and E15_run2, the repeated E15 run)
    <runs>/robustness/<exp>/summary.json and nested/fold_scores.json   (20_robustness.py)
    <runs>/features/meta.json, X_*.npy (10_extract_features.py)
    <data>/Audio, Lyrics, MIDIs        optional, for the class counts before the quality filter

Paired test (Nadeau and Bengio, 2003): d_j = A_j - B_j over the J folds, s_d^2 with ddof = 1,
    t = mean(d) / sqrt((1/J + 1/(K-1)) s_d^2),  df = J - 1, two-sided;  K = 5 folds per repetition.
    95% CI of the difference: mean(d) +- t_{0.975, J-1} sqrt((1/J + 1/(K-1)) s_d^2).
    A configuration run as a single 5-fold pass (E13, E15) is paired with the first repetition of the other.
    The ordinary paired t-test (p_t) is reported next to it where the paper does.

Writes <out>/ (default <runs>/analysis):
    tables.md      all tables and the numbers quoted in the text, in the order of the paper (Weighted F1 in %)
    pairs.csv      every paired comparison computed here
    numbers.json   the same values in machine-readable form
    figures/       the three figures of the paper with data

Run:
    python 30_analysis.py [--runs results/runs] [--data mer/data] [--out results/runs/analysis]
The output contains no timestamps, so re-running it gives identical files.
"""
import argparse
import collections
import csv
import glob
import json
import os
import re
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
K = 5
CLUSTERS = ["Dynamic", "Happy", "Sad", "Relaxing", "Anxious"]
CODES = ["E%d" % i for i in range(1, 25)]


# ------------------------------------------------------------------ loading and tests
class Runs:
    def __init__(self, root):
        self.root = root
        self.cache = {}

    def run(self, code):
        if code not in self.cache:
            fs = sorted(glob.glob(os.path.join(self.root, code, "**", "*_results_*.json"), recursive=True))
            if not fs:
                raise FileNotFoundError("no *_results_*.json under %s" % os.path.join(self.root, code))
            self.cache[code] = json.load(open(fs[-1], encoding="utf-8"))
        return self.cache[code]

    def has(self, code):
        return bool(glob.glob(os.path.join(self.root, code, "**", "*_results_*.json"), recursive=True))

    def sub(self, spec):
        code, key = spec.split(":")
        return self.run(code)[key]

    def submodels(self, code):
        return {k: v for k, v in self.run(code).items() if isinstance(v, dict) and "fold_f1_weighted" in v}


def n_clips(m):
    """Clips per repetition, from the pooled confusion matrix."""
    reps = max(1, len(m["fold_f1_weighted"]) // K)
    return int(round(np.asarray(m["confusion_matrix"]).sum() / reps))


def class_counts_after_filter(m):
    reps = max(1, len(m["fold_f1_weighted"]) // K)
    return [int(round(x)) for x in np.asarray(m["confusion_matrix"]).sum(1) / reps]


def nb_test(a, b):
    """Nadeau-Bengio corrected paired t-test on fold scores; returns Δ, CI, t, p (in pp where relevant)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    J = min(len(a), len(b))
    d = a[:J] - b[:J]
    var = d.var(ddof=1)
    se = np.sqrt(var * (1.0 / J + 1.0 / (K - 1)))
    if se == 0:
        return dict(delta=d.mean() * 100, ci_lo=d.mean() * 100, ci_hi=d.mean() * 100, t=float("nan"),
                    p_nb=float("nan"), p_t=float("nan"), J=J)
    t = d.mean() / se
    half = stats.t.ppf(0.975, J - 1) * se
    return dict(delta=d.mean() * 100, ci_lo=(d.mean() - half) * 100, ci_hi=(d.mean() + half) * 100, t=float(t),
                p_nb=float(2 * stats.t.sf(abs(t), J - 1)), p_t=float(stats.ttest_rel(a[:J], b[:J]).pvalue), J=J)


def fmt_p(p):
    if p != p:
        return "nan"
    if p < 1e-3:
        m, e = ("%.2e" % p).split("e")
        return "%s×10^%d" % (m, int(e))
    return "%#.3g" % p


def sgn(x):
    return "%+.2f" % x


def epoch1_folds(m):
    """Folds in which early stopping restored the weights of the first epoch (val_loss minimal at epoch 1)."""
    return sum(int(np.argmin(h["val_loss"])) == 0 for h in m.get("all_histories", []) if h.get("val_loss"))


# ------------------------------------------------------------------ report
class Report:
    def __init__(self, runs):
        self.R = runs
        self.lines = []
        self.pairs = []
        self.numbers = collections.OrderedDict()

    def w(self, s=""):
        self.lines.append(s)

    def num(self, key, value):
        self.numbers[key] = value
        return value

    def mean(self, spec, metric="f1_weighted"):
        return self.R.sub(spec)[metric + "_mean"] * 100

    def std(self, spec, metric="f1_weighted"):
        return self.R.sub(spec)[metric + "_std"] * 100

    def pair(self, a, b, metric="f1_weighted", group=""):
        A, B = self.R.sub(a), self.R.sub(b)
        r = nb_test(A["fold_" + metric], B["fold_" + metric])
        fa, fb = A["fold_" + metric], B["fold_" + metric]
        # a single 5-fold pass (E13, E15) is paired with the first repetition of the other run:
        # report the means over the paired folds, so that mean_A - mean_B equals delta
        J = r["J"]
        mean_A = A[metric + "_mean"] * 100 if len(fa) == J else float(np.mean(fa[:J])) * 100
        mean_B = B[metric + "_mean"] * 100 if len(fb) == J else float(np.mean(fb[:J])) * 100
        r.update(A=a, B=b, metric=metric, group=group, mean_A=mean_A, mean_B=mean_B, n=n_clips(A))
        self.pairs.append(r)
        self.numbers["pair %s - %s (%s)" % (a, b, metric)] = {k: r[k] for k in (
            "mean_A", "mean_B", "delta", "ci_lo", "ci_hi", "t", "p_nb", "p_t", "J", "n")}
        return r

    def table(self, header, rows):
        self.w("| " + " | ".join(header) + " |")
        self.w("|" + "---|" * len(header))
        for r in rows:
            self.w("| " + " | ".join(str(x) for x in r) + " |")
        self.w()


def build(rep, data_dir, runs_dir):
    R, w = rep.R, rep.w
    w("# Results of the paper, recomputed from the result files")
    w()
    w("> Generated by `30_analysis.py`. Do not edit by hand. Weighted F1 in % unless stated otherwise;")
    w("> Δ = mean of the fold-level differences A − B in pp; p = Nadeau-Bengio corrected; p_t = ordinary paired t-test.")
    w()

    # -------------------------------------------------- dataset
    w("## Class distribution of the four subsets")
    w()
    after = {"Audio-only": R.sub("E21:SVM_MERT"), "Lyrics-matched": R.sub("E23:SVM_AUDIO"),
             "MIDI-matched": R.sub("E24:SVM_MIDI"), "MIDI ∩ Lyrics": R.sub("E24:SVM_LYRICS")}
    orig = original_counts(data_dir)
    rows = []
    for name, m in after.items():
        if orig:
            o = orig[name]
            rows.append([name, "Original"] + o + [sum(o)])
        a = class_counts_after_filter(m)
        rep.num("filtered counts %s" % name, a)
        rows.append([name, "Filtered"] + a + [sum(a)])
    rep.table(["Subset", "Stage", "C1", "C2", "C3", "C4", "C5", "n"], rows)
    if orig:
        removed = [sum(orig[k]) - sum(class_counts_after_filter(m)) for k, m in after.items()]
        rep.num("clips removed by the filter", removed)
        w("- Clips removed by the quality filter: %s (audio-only, lyrics-matched, MIDI-matched, MIDI ∩ lyrics)." %
          ", ".join(map(str, removed)))
        for name in ("Audio-only", "Lyrics-matched"):
            o, a = orig[name], class_counts_after_filter(after[name])
            share = max(abs(a[c] / sum(a) - o[c] / sum(o)) for c in range(5)) * 100
            w("- %s: largest / smallest cluster %.2f after the filter against %.2f before; class shares change by "
              "at most %.2f pp." % (name, max(a) / min(a), max(o) / min(o), share))
        w()
    else:
        w("Original counts: pass `--data` (dataset directory) to count them.")
        w()

    # -------------------------------------------------- research questions
    RQ = [("RQ1", "E21:SVM_CONCAT", "E21:SVM_MERT"), ("RQ1", "E21:ENSEMBLE_2WAY", "E21:SVM_MERT"),
          ("RQ2", "E23:EARLY_FUSION", "E23:SVM_AUDIO"), ("RQ2 (replication)", "E22:EARLY_FUSION", "E22:SVM_AUDIO"),
          ("RQ3", "E23:FULL_FUSION", "E23:EARLY_FUSION")]
    w("## Answers to the research questions")
    w()
    rows = []
    for g, a, b in RQ:
        r, m = rep.pair(a, b, group=g), rep.pair(a, b, "f1_macro", group=g)
        rows.append([g, "%s → %s" % (b, a), r["n"], "%.2f → %.2f" % (r["mean_B"], r["mean_A"]), sgn(r["delta"]),
                     "[%s, %s]" % (sgn(r["ci_lo"]), sgn(r["ci_hi"])), "%.2f" % r["t"], fmt_p(r["p_nb"]),
                     "%.2f → %.2f" % (m["mean_B"], m["mean_A"]), sgn(m["delta"]), fmt_p(m["p_nb"])])
    rep.table(["RQ", "Base → added", "n", "W-F1", "Δ", "95% CI", "t", "p", "Macro F1", "Δ macro", "p macro"], rows)
    p_rq = {g: rep.pair(a, b, group="holm")["p_nb"] for g, a, b in (RQ[0], RQ[2], RQ[4])}
    ps = sorted(p_rq.values())
    holm = [min(1.0, ps[i] * (3 - i)) for i in range(3)]
    w("Holm adjustment over the three primary tests (RQ1 concatenation, RQ2 in E23, RQ3): "
      "ordered p %s → adjusted %s." % (", ".join(fmt_p(p) for p in ps), ", ".join("%#.2g" % p for p in holm)))
    rep.num("holm adjusted", holm)
    w()

    # -------------------------------------------------- F1 of the chain
    CHAIN = ["E1:FC_CSV_baseline", "E2:SVM_CSV", "E2:SVM_ALL", "E9:SVM_MERT_baseline", "E11:FC_CLAP",
             "E16:SVM_LATEFUSION", "E22:EARLY_FUSION", "E23:EARLY_FUSION", "E23:FULL_FUSION", "E24:FULL_FUSION"]
    lead_codes = ["E17", "E18", "E19", "E20", "E21"]
    best = {}
    for e in lead_codes:
        subs = R.submodels(e)
        n_max = max(len(m["fold_f1_weighted"]) for m in subs.values())
        best[e] = max((m["f1_weighted_mean"], k) for k, m in subs.items() if len(m["fold_f1_weighted"]) == n_max)[1]
    LEAD = ["%s:%s" % (e, best[e]) for e in reversed(lead_codes)]
    OUTSIDE = ["E12:CLAP_FT_MERT_SVM", "E15:SupCon_baseline", "E19:OVR_SVM", "E20:WEIGHTED_FUSION"]
    w("## F1 of the incremental fusion chain, the leading audio-only approaches and the comparison groups")
    w()
    rows = []
    for title, group in (("Chain and controls", CHAIN), ("Best submodel of E17-E21", LEAD), ("Outside the chain", OUTSIDE)):
        rows.append(["*%s*" % title, "", "", "", ""])
        for s in group:
            m = R.sub(s)
            rep.num("mean %s" % s, [rep.mean(s), rep.std(s)])
            rows.append([s.split(":")[0], s.split(":")[1], n_clips(m), "%.2f ± %.2f" % (rep.mean(s), rep.std(s)),
                         len(m["fold_f1_weighted"])])
    rep.table(["Code", "Submodel", "n", "W-F1 (mean ± sd)", "folds"], rows)
    same = []
    for a, b in (("E16:SVM_CONCAT", "E19:BASELINE_CONCAT"), ("E16:SVM_CONCAT", "E20:SVM_AUDIO"),
                 ("E16:SVM_LATEFUSION", "E17:SVM_LATEFUSION"), ("E18:SVM_MERT", "E21:SVM_MERT"),
                 ("E18:SVM_CLAP", "E21:SVM_CLAP")):
        same.append("%s = %s: %s" % (a, b, "identical predictions" if R.sub(a)["all_y_pred"] == R.sub(b)["all_y_pred"]
                                      else "DIFFERENT"))
    w("Submodels with the same specification in different runs: " + "; ".join(same) + ".")
    w()

    # -------------------------------------------------- pairwise comparisons
    T7 = [("Within the design", "E9:SVM_MERT_baseline", "E2:SVM_CSV"),
          ("Within the design", "E9:SVM_MERT_baseline", "E11:SVM_CLAP"),
          ("Within the design", "E12:CLAP_FT_SVM", "E11:SVM_CLAP"),
          ("Within the design", "E12:CLAP_FT_HEAD", "E11:FC_CLAP"),
          ("Within the design", "E12:CLAP_FT_MERT_SVM", "E16:SVM_CONCAT"),
          ("Within the design", "E18:SVM_BEATs", "E18:SVM_MERT"),
          ("Within the design", "E18:SVM_BEATs", "E18:SVM_CLAP"),
          ("Within the design", "E21:SVM_CONCAT", "E21:ENSEMBLE_2WAY"),
          ("Within the design", "E23:SVM_AUDIO_MEL", "E23:SVM_AUDIO"),
          ("Replication E23 vs E22", "E23:EARLY_FUSION", "E22:EARLY_FUSION"),
          ("Replication E23 vs E22", "E23:WEIGHTED_FUSION", "E22:WEIGHTED_FUSION"),
          ("Replication E23 vs E22", "E23:FULL_FUSION", "E22:EARLY_FUSION"),
          ("Replication E23 vs E22", "E23:SVM_AUDIO", "E22:SVM_AUDIO")]
    w("## Pairwise comparisons between submodels")
    w()
    rows = []
    for g, a, b in T7:
        r = rep.pair(a, b, group=g)
        rows.append([g, "%s − %s" % (a, b), "%.2f / %.2f" % (r["mean_A"], r["mean_B"]), sgn(r["delta"]), fmt_p(r["p_nb"])])
    rep.table(["Group", "A − B", "F1 A / B", "Δ", "p"], rows)

    # -------------------------------------------------- robustness
    rob = load_robustness(os.path.join(runs_dir, "robustness"))
    w("## Robustness of the answers: Δ Weighted F1 (pp) and corrected p under seven settings")
    w()
    if rob:
        SETTINGS = [("Partition seed 42 (main)", "seeds", 42), ("Partition seed 0", "seeds", 0),
                    ("Partition seed 1", "seeds", 1), ("Partition seed 2", "seeds", 2),
                    ("Partition seed 3", "seeds", 3), ("Nested search of C and gamma", "nested", 42),
                    ("Without the energy filter", "norms", 42)]
        PR = [("RQ1a", "RQ1, concatenation"), ("RQ1b", "RQ1, late fusion"), ("RQ2", "RQ2"), ("RQ3", "RQ3")]
        rows, nsig = [], collections.Counter()
        for lab, exp, seed in SETTINGS:
            row = [lab]
            for k, _ in PR:
                r = rob[(exp, seed, k)]
                nsig[k] += r["p_nb"] < 0.05
                row.append("%s (%s)" % (sgn(r["delta_pp"]), fmt_p(r["p_nb"])))
                rep.num("robustness %s %s %s" % (exp, seed, k), [r["delta_pp"], r["p_nb"], r["n"]])
            rows.append(row)
        rep.table(["Setting"] + [t for _, t in PR], rows)
        w("Settings with p < 0.05: " + ", ".join("%s %d/7" % (k, nsig[k]) for k, _ in PR) + ".")
        for k, _ in PR:
            ds = [rob[(e, s, k)]["delta_pp"] for _, e, s in SETTINGS]
            w("- %s: Δ from %s to %s pp over the seven settings; mean over the five partitions %s pp." % (
                k, sgn(min(ds)), sgn(max(ds)), sgn(np.mean([rob[("seeds", s, k)]["delta_pp"] for s in (42, 0, 1, 2, 3)]))))
        w("- E23 EARLY_FUSION under the nested search: %.2f; without the energy filter (n = %d): %.2f." % (
            rob[("nested", 42, "RQ2")]["mean_A"], rob[("norms", 42, "RQ2")]["n"], rob[("norms", 42, "RQ2")]["mean_A"]))
        fs_path = os.path.join(runs_dir, "robustness", "nested", "fold_scores.json")
        if os.path.isfile(fs_path):
            fsc = json.load(open(fs_path, encoding="utf-8"))
            Cs = [p["C"] for e in fsc for m in e["models"].values() for p in m["params"] if p and "C" in p]
            w("- Nested search: C between 1 and 5 in %d of %d selections." % (sum(1 <= c <= 5 for c in Cs), len(Cs)))
            rep.num("nested C in [1, 5]", [sum(1 <= c <= 5 for c in Cs), len(Cs)])
        seeds_path = os.path.join(runs_dir, "robustness", "seeds", "fold_scores.json")
        if os.path.isfile(seeds_path):
            # the main partition (seed 42) of the robustness runs against the main runs E21 and E23, fold by fold
            main = {(e["population"], k): [f["f1_weighted"] for f in m["folds"]]
                    for e in json.load(open(seeds_path, encoding="utf-8")) if e["seed"] == 42
                    for k, m in e["models"].items()}
            for pop, k, spec in (("AO", "SVM_MERT", "E21:SVM_MERT"), ("AO", "SVM_CONCAT", "E21:SVM_CONCAT"),
                                 ("AO", "ENSEMBLE_2WAY", "E21:ENSEMBLE_2WAY"), ("LY", "SVM_AUDIO", "E23:SVM_AUDIO"),
                                 ("LY", "EARLY_FUSION", "E23:EARLY_FUSION"), ("LY", "FULL_FUSION", "E23:FULL_FUSION")):
                if (pop, k) not in main:
                    continue
                a, b = np.asarray(main[(pop, k)]), np.asarray(R.sub(spec)["fold_f1_weighted"])
                w("- Seed 42 %s against %s: %d of %d folds differ; mean %.2f against %.2f (difference %.2f pp)." % (
                    k, spec, int((np.abs(a - b) > 1e-12).sum()), len(a), a.mean() * 100, b.mean() * 100,
                    (a.mean() - b.mean()) * 100))
        w()
    else:
        w("Not found: run `20_robustness.py` (group G7) first.")
        w()

    # -------------------------------------------------- per cluster
    w("## Per-cluster F1 of the configuration that anchors each tier")
    w()
    rows = []
    for s in ("E9:SVM_MERT_baseline", "E16:SVM_LATEFUSION", "E22:SVM_AUDIO", "E22:EARLY_FUSION", "E23:SVM_AUDIO",
              "E23:EARLY_FUSION", "E23:FULL_FUSION"):
        v = R.sub(s)["f1_per_class_mean"]
        rep.num("per cluster %s" % s, [v[c] * 100 for c in CLUSTERS])
        rows.append([s, n_clips(R.sub(s))] + ["%.2f" % (v[c] * 100) for c in CLUSTERS])
    rep.table(["Configuration", "n"] + CLUSTERS, rows)
    for run in ("E22", "E23"):
        g = {c: round(R.sub(run + ":EARLY_FUSION")["f1_per_class_mean"][c] * 100, 2)
             - round(R.sub(run + ":SVM_AUDIO")["f1_per_class_mean"][c] * 100, 2) for c in CLUSTERS}
        w("- Lyrics gain per cluster in %s (EARLY_FUSION − SVM_AUDIO): %s." % (
            run, ", ".join("%s %s" % (c, sgn(g[c])) for c in CLUSTERS)))
    pc = lambda s: {c: round(R.sub(s)["f1_per_class_mean"][c] * 100, 2) for c in CLUSTERS}
    g = {c: pc("E23:EARLY_FUSION")[c] - pc("E22:EARLY_FUSION")[c] for c in CLUSTERS}
    w("- E23 EARLY_FUSION − E22 EARLY_FUSION per cluster: %s." % ", ".join("%s %s" % (c, sgn(g[c])) for c in CLUSTERS))
    g = {c: pc("E22:EARLY_FUSION")[c] - pc("E9:SVM_MERT_baseline")[c] for c in CLUSTERS}
    w("- E22 EARLY_FUSION (732 clips) − E9 SVM_MERT_baseline (857 clips) per cluster, across populations: %s." %
      ", ".join("%s %s" % (c, sgn(g[c])) for c in CLUSTERS))
    w()

    # -------------------------------------------------- ordinary vs corrected
    T10 = [("E21:ENSEMBLE_2WAY", "E21:SVM_MERT"), ("E16:SVM_LATEFUSION", "E9:SVM_MERT_baseline"),
           ("E9:SVM_MERT_baseline", "E11:SVM_CLAP"), ("E21:SVM_MERT", "E21:SVM_CLAP"), ("E2:SVM_ALL", "E2:SVM_CSV"),
           ("E22:WEIGHTED_FUSION", "E22:EARLY_FUSION"), ("E12:CLAP_FT_MERT_SVM", "E16:SVM_CONCAT"),
           ("E19:OVR_SVM", "E19:BASELINE_CONCAT"), ("E20:LATE_FUSION_3WAY", "E20:SVM_AUDIO"),
           ("E4:LSTM_PANNs_baseline", "E3:LSTM_VGGish_baseline")]
    w("## Comparisons significant under the ordinary paired t-test but not after the correction")
    w()
    rows = []
    for a, b in T10:
        r = rep.pair(a, b, group="ordinary vs corrected")
        rows.append(["%s − %s" % (a, b), fmt_p(r["p_t"]), fmt_p(r["p_nb"]),
                     "yes" if r["p_t"] < 0.05 <= r["p_nb"] else "NO"])
    rep.table(["Comparison", "p_t", "p_NB", "p_t < 0.05 ≤ p_NB"], rows)

    # -------------------------------------------------- numbers quoted in the text
    w("## Other comparisons quoted in the text")
    w()
    TXT = [("E2:SVM_ALL", "E2:SVM_CSV"), ("E10:SVM_FUSED", "E9:SVM_MERT_baseline"),
           ("E14:MERT95M_FT", "E9:SVM_MERT_baseline"), ("E15:SupCon_baseline", "E9:SVM_MERT_baseline"),
           ("E13:MERT_LoRA_baseline", "E9:SVM_MERT_baseline"), ("E12:CLAP_FT_MERT_SVM", "E9:SVM_MERT_baseline"),
           ("E19:OVR_SVM", "E19:BASELINE_CONCAT"), ("E19:OVR_SVM", "E19:OVR_SVM_SMOTE"),
           ("E16:SVM_CONCAT", "E16:SVM_LATEFUSION"), ("E16:SVM_LATEFUSION", "E9:SVM_MERT_baseline"),
           ("E16:SVM_CONCAT", "E9:SVM_MERT_baseline"), ("E8:FusionMLP_baseline", "E7:Ensemble_baseline"),
           ("E21:SVM_MERT", "E21:SVM_HC"), ("E21:SVM_MERT", "E21:SVM_CLAP"),
           ("E6:FC_Lyrics_baseline", "E23:SVM_LYRICS"), ("E22:LATE_FUSION", "E22:EARLY_FUSION"),
           ("E22:WEIGHTED_FUSION", "E22:EARLY_FUSION"), ("E23:WEIGHTED_FUSION", "E23:EARLY_FUSION"),
           ("E20:LATE_FUSION_3WAY", "E20:SVM_AUDIO"), ("E20:WEIGHTED_FUSION", "E20:SVM_AUDIO"),
           ("E4:FC_PANNs_baseline", "E3:FC_VGGish_baseline"), ("E4:CNN1D_PANNs_baseline", "E3:CNN1D_VGGish_baseline"),
           ("E4:LSTM_PANNs_baseline", "E3:LSTM_VGGish_baseline"),
           ("E5:VGG16_MelSpec_baseline", "E5:CNN2D_MelSpec_baseline"),
           ("E5:MobileNetV2_MelSpec_baseline", "E5:CNN2D_MelSpec_baseline")]
    rows = []
    for a, b in TXT:
        r = rep.pair(a, b, group="text")
        rows.append(["%s − %s" % (a, b), r["J"], "%.2f / %.2f" % (r["mean_A"], r["mean_B"]), sgn(r["delta"]),
                     fmt_p(r["p_nb"]), fmt_p(r["p_t"])])
    rep.table(["A − B", "J", "F1 A / B", "Δ", "p", "p_t"], rows)

    w("## Other numbers quoted in the text")
    w()
    single = ["E1:CNN1D_CSV_baseline", "E1:CNN1D_CSV_augmented", "E5:CNN2D_MelSpec_baseline", "E6:FC_Lyrics_baseline",
              "E7:Ensemble_baseline", "E8:FusionMLP_baseline", "E10:SVM_FUSED", "E11:SVM_CLAP", "E14:MERT95M_FT",
              "E18:ENSEMBLE_BMC", "E19:OVR_SVM_SMOTE", "E20:SVM_MELODIC", "E21:SVM_MERT", "E22:SVM_AUDIO",
              "E22:LATE_FUSION", "E22:WEIGHTED_FUSION", "E23:SVM_LYRICS", "E23:SVM_MERT", "E23:SVM_MELODIC_BP",
              "E23:WEIGHTED_FUSION", "E24:SVM_AUDIO"]
    rep.table(["Submodel", "n", "W-F1 (mean ± sd)"],
              [[s, n_clips(R.sub(s)), "%.2f ± %.2f" % (rep.mean(s), rep.std(s))] for s in single])
    for s in single:
        rep.num("mean %s" % s, [rep.mean(s), rep.std(s)])

    AUG = [("E1", "FC_CSV"), ("E1", "CNN1D_CSV"), ("E3", "FC_VGGish"), ("E3", "CNN1D_VGGish"), ("E3", "LSTM_VGGish"),
           ("E4", "FC_PANNs"), ("E4", "CNN1D_PANNs"), ("E4", "LSTM_PANNs"), ("E5", "FC_MelSpec"),
           ("E5", "CNN2D_MelSpec"), ("E5", "VGG16_MelSpec"), ("E5", "MobileNetV2_MelSpec"), ("E9", "SVM_MERT"),
           ("E9", "FC_MERT"), ("E9", "LR_MERT")]
    aug = [rep.pair("%s:%s_augmented" % x, "%s:%s_baseline" % x, group="augmentation") for x in AUG]
    aug.append(rep.pair("E17:SVM_LATEFUSION_AUG", "E17:SVM_LATEFUSION", group="augmentation"))
    w("- Augmentation: %d within-run pairs, Δ from %s to %s pp, smallest p %s, significant: %d." % (
        len(aug), sgn(min(r["delta"] for r in aug)), sgn(max(r["delta"] for r in aug)),
        fmt_p(min(r["p_nb"] for r in aug)), sum(r["p_nb"] < 0.05 for r in aug)))

    lead6 = ["E16:SVM_LATEFUSION"] + LEAD
    vals = [rep.mean(s) for s in lead6]
    ps = []
    n_same = 0
    for i in range(len(lead6)):
        for j in range(i + 1, len(lead6)):
            if R.sub(lead6[i])["all_y_pred"] == R.sub(lead6[j])["all_y_pred"]:
                n_same += 1
            else:
                ps.append(rep.pair(lead6[i], lead6[j], group="leading audio-only")["p_nb"])
    w("- Six leading audio-only approaches: %.2f to %.2f (spread %.2f pp); %d pairs identical fold by fold, "
      "the other %d with p from %.3f to %.3f." % (min(vals), max(vals), max(vals) - min(vals), n_same, len(ps), min(ps), max(ps)))

    e23 = round(rep.mean("E23:EARLY_FUSION"), 2)
    w("- Cross-population subtraction (E23 EARLY_FUSION on 732 clips minus audio-only on 857): "
      "%s against E16 SVM_CONCAT, %s against E16 SVM_LATEFUSION, %s against E9; population shift E23 SVM_MERT − E9: %s pp." % (
          sgn(e23 - round(rep.mean("E16:SVM_CONCAT"), 2)), sgn(e23 - round(rep.mean("E16:SVM_LATEFUSION"), 2)),
          sgn(e23 - round(rep.mean("E9:SVM_MERT_baseline"), 2)),
          sgn(round(rep.mean("E23:SVM_MERT"), 2) - round(rep.mean("E9:SVM_MERT_baseline"), 2))))

    ext = [("E11:SVM_CLAP", "CLAP-LAION_audio + SVM, Li et al.", 49.00),
           ("E16:SVM_LATEFUSION", "CLAP-LAION_audio + SVM, Li et al.", 49.00),
           ("E16:SVM_LATEFUSION", "Panda and Paiva, Combined", 47.21),
           ("E16:SVM_LATEFUSION", "Panda et al., SA+MA", 64.00), ("E20:SVM_AUDIO", "Panda et al., SA+MA", 64.00),
           ("E22:EARLY_FUSION", "Malheiro et al., Audio+Lyrics", 63.90),
           ("E23:FULL_FUSION", "Malheiro et al., Audio+Lyrics", 63.90),
           ("E23:SVM_LYRICS", "Malheiro et al., Lyrics-only", 44.20)]
    w("- External benchmarks (reported values, context only): " + "; ".join(
        "%s − %s (%.2f): %s" % (s, name, v, sgn(round(rep.mean(s), 2) - v)) for s, name, v in ext) + ".")

    # every neural head with training histories, not a fixed list
    ep = {"%s:%s" % (e, k): epoch1_folds(m) for e in ("E1", "E3", "E5", "E6", "E7", "E8")
          for k, m in R.submodels(e).items() if m.get("all_histories")}
    ep = {s: n for s, n in ep.items() if n > 0}
    pn = [epoch1_folds(R.sub("E4:%s_PANNs_%s" % (h, c))) for h in ("FC", "CNN1D", "LSTM") for c in ("baseline", "augmented")]
    w("- Folds in which early stopping restored the first epoch: " + ", ".join("%s %d" % kv for kv in ep.items())
      + "; PANNs heads of E4: %d to %d." % (min(pn), max(pn)))
    rep.num("epoch-1 folds", dict(ep, PANNs=[min(pn), max(pn)]))
    w("- E5 CNN2D_MelSpec_baseline folds below 28%%: %d." % sum(f < 0.28 for f in R.sub("E5:CNN2D_MelSpec_baseline")["fold_f1_weighted"]))
    hc = sorted((m["f1_weighted_mean"] * 100, "%s:%s" % (e, k)) for e in ("E1", "E2") for k, m in R.submodels(e).items())
    old = sorted((m["f1_weighted_mean"] * 100, "%s:%s" % (e, k)) for e in ("E1", "E3", "E4", "E5", "E6", "E7", "E8")
                 for k, m in R.submodels(e).items())
    w("- Handcrafted configurations (E1, E2), all submodels: %s." % ", ".join("%s %.2f" % (s, f) for f, s in hc))
    w("- Earlier-generation configurations (E1, E3-E8): two lowest %s; the others from %.2f (%s) to %.2f (%s)." % (
        ", ".join("%s %.2f" % (s, f) for f, s in old[:2]), old[2][0], old[2][1], old[-1][0], old[-1][1]))

    meta_path = os.path.join(runs_dir, "features", "meta.json")
    if os.path.isfile(meta_path):
        meta = json.load(open(meta_path, encoding="utf-8"))
        lab, kept = np.asarray(meta["labels"]), np.asarray(meta["kept_rms"], dtype=bool)
        w("- Energy filter: %d of the %d clips removed from the audio-only set are Sad; Sad share before filtering %.1f%%." % (
            int(((lab == 2) & ~kept).sum()), int((~kept).sum()), 100 * (lab == 2).mean()))
        dims = []
        for k in ("mert", "clap", "bert", "melodic"):
            p = os.path.join(runs_dir, "features", "X_%s.npy" % k)
            dims.append(np.load(p, mmap_mode="r").shape[1] if os.path.isfile(p) else None)
        w("- Feature dimensions: MERT %s, CLAP %s, Sentence-BERT %s, melody %s." % tuple(dims))
        if data_dir and os.path.isdir(os.path.join(data_dir, "Lyrics")):
            for line in data_stats(data_dir, meta):
                w(line)

    for e in ("E20", "E22", "E23", "E24"):
        o = R.run(e)
        st = o.get("dataset_stats", {})
        a = o.get("alpha_per_fold", st.get("alpha_per_fold"))
        n = o.get("alpha_inner_val_n_per_fold", st.get("alpha_inner_val_n_per_fold"))
        if a is not None:
            a = np.asarray(a, float)
            w("- α of %s WEIGHTED_FUSION over %d folds: mean %.3f, median %.2f, range %.2f to %.2f; inner validation size %s." % (
                e, len(a), a.mean(), np.median(a), a.min(), a.max(), "%d-%d" % (min(n), max(n)) if n else "n/a"))

    if R.has("E15_run2"):
        a, b = R.sub("E15:SupCon_baseline"), R.sub("E15_run2:SupCon_baseline")
        w("- E15 repeated independently: fold-level predictions %s." % (
            "identical" if a["all_y_pred"] == b["all_y_pred"] else "DIFFERENT"))
    w()


def data_stats(data_dir, meta):
    """Statistics read from the dataset itself, on the clips kept by the quality filter (features/meta.json)."""
    sys.path.insert(0, os.path.join(HERE, "mer"))
    out = []
    kept = {s for s, k in zip(meta["stems"], meta["kept_rms"]) if k}
    # MIDI files that cannot be parsed enter E24 as zero vectors
    try:
        from feature_extraction.midi_features import extract_midi_features
        midi = sorted(f for f in glob.glob(os.path.join(data_dir, "MIDIs", "**", "*.mid"), recursive=True)
                      if os.path.splitext(os.path.basename(f))[0] in kept)
        zero = [os.path.basename(f) for f in midi if extract_midi_features(f).sum() == 0]
        out.append("- MIDI files of kept clips that cannot be parsed (zero vectors in E24): %d of %d (%s)." % (
            len(zero), len(midi), ", ".join(zero) or "none"))
    except ImportError as exc:
        out.append("- MIDI parsing check skipped (%s)." % exc)
    # Sentence-BERT truncation: word pieces of the cleaned lyrics against the encoder's max_seq_length
    try:
        from e22_audio_lyrics import _build_lyrics_map, _clean_lyrics
        from configs.config import BERT_SOURCE
        from transformers import AutoTokenizer
        if os.path.isdir(BERT_SOURCE):
            cfg_path = os.path.join(BERT_SOURCE, "sentence_bert_config.json")
        else:
            from huggingface_hub import hf_hub_download
            cfg_path = hf_hub_download(BERT_SOURCE, "sentence_bert_config.json")
        limit = json.load(open(cfg_path, encoding="utf-8"))["max_seq_length"]
        tok = AutoTokenizer.from_pretrained(BERT_SOURCE)
        lyrics = _build_lyrics_map(os.path.join(data_dir, "Lyrics"))
        stems = sorted(kept & set(lyrics))
        lens = [len(tok(_clean_lyrics(lyrics[s]))["input_ids"]) for s in stems]
        over = sum(n > limit for n in lens)
        out.append("- Lyrics longer than the Sentence-BERT limit of %d word pieces: %d of %d (%.2f%%)." % (
            limit, over, len(stems), 100.0 * over / len(stems)))
    except Exception as exc:  # the tokenizer must be available locally or downloadable
        out.append("- Lyrics truncation check skipped (%s: %s)." % (type(exc).__name__, exc))
    return out


def original_counts(data_dir):
    if not data_dir or not os.path.isdir(os.path.join(data_dir, "Audio")):
        return None

    def files(sub):
        return [f for f in glob.glob(os.path.join(data_dir, sub, "**", "*"), recursive=True)
                if os.path.isfile(f) and not os.path.basename(f).startswith(".")]
    stem = lambda f: os.path.splitext(os.path.basename(f))[0]
    audio = {stem(f): int(re.search(r"Cluster (\d)", f).group(1)) for f in files("Audio")}
    ly, mi = {stem(f) for f in files("Lyrics")}, {stem(f) for f in files("MIDIs")}
    cnt = lambda keys: [collections.Counter(audio[s] for s in keys if s in audio)[c] for c in range(1, 6)]
    return {"Audio-only": cnt(audio), "Lyrics-matched": cnt(ly), "MIDI-matched": cnt(mi), "MIDI ∩ Lyrics": cnt(ly & mi)}


def load_robustness(root):
    out = {}
    for exp in ("seeds", "nested", "norms"):
        p = os.path.join(root, exp, "summary.json")
        if not os.path.isfile(p):
            return None
        for r in json.load(open(p, encoding="utf-8")):
            if r["metric"] == "f1_weighted":
                out[(exp, r["seed"], r["pair"])] = r
    return out


# ------------------------------------------------------------------ figures
TIER_COLOR = {1: "#9dc3e6", 2: "#2e75b6", 3: "#c55a11", 4: "#1f4e79"}
TIER_NAME = {1: "Tier 1, single representation", 2: "Tier 2, audio fusion", 3: "Tier 3, + lyrics", 4: "Tier 4, + melody"}
# Figure 2 uses only the within-run pairs of the research questions (Table 6): RQ1 in E21, RQ2 and RQ3 in E23.
TIER = {"E21:SVM_MERT": 1, "E21:SVM_CLAP": 1, "E21:SVM_CONCAT": 2, "E21:ENSEMBLE_2WAY": 2, "E23:SVM_AUDIO": 2,
        "E22:EARLY_FUSION": 3, "E23:EARLY_FUSION": 3, "E23:FULL_FUSION": 4}


# Figure 2a and 2b are placed one above the other at the full text width (about 5 in), so they are drawn at
# that width with 6.5-8 pt text and are not scaled down in the manuscript.
FIG_W = 5.0


def figures(R, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True,
                         "figure.dpi": 200, "savefig.bbox": "tight"})
    os.makedirs(out, exist_ok=True)

    def legend(fig, tiers):
        h = [plt.Rectangle((0, 0), 1, 1, fc=TIER_COLOR[k], ec="#333", lw=.6) for k in tiers]
        fig.legend(h, [TIER_NAME[k] for k in tiers], fontsize=7, ncol=2, loc="lower center",
                   bbox_to_anchor=(.5, 1.0), frameon=False)

    def p_of(a, b):
        return nb_test(R.sub(a)["fold_f1_weighted"], R.sub(b)["fold_f1_weighted"])["p_nb"]

    # 1. F1 across the four tiers
    spec = ["E21:SVM_MERT", "E21:SVM_CLAP", "E21:SVM_CONCAT", "E21:ENSEMBLE_2WAY", "E23:SVM_AUDIO",
            "E23:EARLY_FUSION", "E23:FULL_FUSION"]
    mu = [R.sub(s)["f1_weighted_mean"] * 100 for s in spec]
    sd = [R.sub(s)["f1_weighted_std"] * 100 for s in spec]
    fig, ax = plt.subplots(figsize=(FIG_W, 3.1))
    x = np.arange(len(spec))
    ax.bar(x, mu, yerr=sd, capsize=3, color=[TIER_COLOR[TIER[s]] for s in spec], edgecolor="#333", linewidth=.6, width=.62)
    for i, v in enumerate(mu):
        ax.text(i, v + sd[i] + .7, "%.2f" % v, ha="center", fontsize=7, fontweight="bold")
    ax.axvline(3.5, color="#444", lw=1.1, ls=(0, (6, 4)))
    ax.text(1.5, 88.0, "E21, n = %d clips" % n_clips(R.sub(spec[0])), ha="center", fontsize=8, fontweight="bold")
    ax.text(5.0, 88.0, "E23, n = %d clips" % n_clips(R.sub(spec[4])), ha="center", fontsize=8, fontweight="bold")

    def arc(i, j, y, p):
        hi = p < 0.05
        c = TIER_COLOR[3] if hi else "#666"
        ax.annotate("", xy=(j, y), xytext=(i, y), arrowprops=dict(arrowstyle="-", lw=1.5 if hi else .9, color=c,
                                                                  connectionstyle="bar,fraction=0.07"))
        ax.text((i + j) / 2.0, y + 2.5, ("p = %#.3g" if hi else "ns (p = %#.3g)") % p, ha="center", fontsize=7,
                fontweight="bold" if hi else "normal", color=c)
    arc(0, 2, 62.0, p_of(spec[2], spec[0]))   # RQ1, concatenation
    arc(0, 3, 75.0, p_of(spec[3], spec[0]))   # RQ1, late fusion
    arc(4, 5, 67.0, p_of(spec[5], spec[4]))   # RQ2
    arc(5, 6, 76.0, p_of(spec[6], spec[5]))   # RQ3
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(":", " ") for s in spec], fontsize=6.5, rotation=30, ha="right",
                       rotation_mode="anchor")
    ax.set_ylabel("Weighted F1 (%)")
    ax.set_ylim(0, 95)
    fig.subplots_adjust(top=.96)
    legend(fig, sorted(set(TIER[s] for s in spec)))
    fig.savefig(os.path.join(out, "F1 across the four tiers of the fusion architecture.png"))
    plt.close(fig)

    # 2. boxplot per tier
    left = ["E21:SVM_MERT", "E21:SVM_CLAP", "E21:SVM_CONCAT", "E21:ENSEMBLE_2WAY"]
    right = ["E23:SVM_AUDIO", "E22:EARLY_FUSION", "E23:EARLY_FUSION", "E23:FULL_FUSION"]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.1), sharey=True, gridspec_kw={"wspace": .06})
    for ax, grp in ((axes[0], left), (axes[1], right)):
        data = [np.asarray(R.sub(s)["fold_f1_weighted"]) * 100 for s in grp]
        bp = ax.boxplot(data, patch_artist=True, widths=.55, tick_labels=[s.replace(":", " ") for s in grp],
                        medianprops=dict(color="#111", lw=1.5), flierprops=dict(marker="o", ms=2.5, mfc="#888", mec="none"))
        for i, b in enumerate(bp["boxes"]):
            b.set_facecolor(TIER_COLOR[TIER[grp[i]]])
            b.set_edgecolor("#333")
            b.set_linewidth(.7)
        runs = sorted({s.split(":")[0] for s in grp}, key=lambda e: int(e[1:]))
        ax.set_title("%s, n = %d clips" % (", ".join(runs), n_clips(R.sub(grp[0]))), fontsize=8, fontweight="bold")
        ax.tick_params(axis="x", labelsize=6.5, labelrotation=30)
        plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    axes[0].set_ylabel("Weighted F1 per fold (%)")
    fig.subplots_adjust(top=.92)
    legend(fig, sorted(set(TIER[s] for s in left + right)))
    fig.savefig(os.path.join(out, "Boxplot of representative submodules for each tier.png"))
    plt.close(fig)

    # 3. confusion matrix of the main configuration
    cm = np.asarray(R.sub("E23:EARLY_FUSION")["confusion_matrix"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True) * 100.0
    fig, ax = plt.subplots(figsize=(5.6, 4.9))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=80)
    for i in range(5):
        for j in range(5):
            v = cmn[i, j]
            hot = (i, j) in ((0, 4), (4, 0))
            ax.text(j, i, "%.2f" % v, ha="center", va="center", fontsize=9,
                    fontweight="bold" if (i == j or hot) else "normal",
                    color="white" if v > 45 else ("#c00000" if hot else "#222"))
            if hot:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, edgecolor="#c00000", lw=2.6))
    ax.set_xticks(range(5))
    ax.set_xticklabels(CLUSTERS, rotation=30, ha="right")
    ax.set_yticks(range(5))
    ax.set_yticklabels(CLUSTERS)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=.82)
    fig.savefig(os.path.join(out, "Confusion matrix for the proposed main configuration E23 EARLY_FUSION.png"))
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--runs", default=os.path.join(HERE, "results", "runs"))
    ap.add_argument("--data", default=os.environ.get("MER_DATA_DIR", os.path.join(HERE, "mer", "data")))
    ap.add_argument("--out", default=None, help="default <runs>/analysis")
    ap.add_argument("--no_figures", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join(a.runs, "analysis")
    R = Runs(a.runs)
    missing = [e for e in CODES if not R.has(e)]
    if missing:
        print("Missing result files for: %s (run 99_master_run.py first)" % " ".join(missing))
        return 1
    rep = Report(R)
    build(rep, a.data, a.runs)
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "tables.md"), "w", encoding="utf-8", newline="\n").write("\n".join(rep.lines) + "\n")
    cols = ["group", "A", "B", "metric", "n", "J", "mean_A", "mean_B", "delta", "ci_lo", "ci_hi", "t", "p_nb", "p_t"]
    with open(os.path.join(out, "pairs.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(cols)
        for r in rep.pairs:
            wr.writerow([("%.6g" % r[c]) if isinstance(r[c], float) else r[c] for c in cols])
    json.dump(rep.numbers, open(os.path.join(out, "numbers.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    if not a.no_figures:
        figures(R, os.path.join(out, "figures"))
    print("Written to %s (tables.md, pairs.csv, numbers.json%s)" % (out, "" if a.no_figures else ", figures/"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
