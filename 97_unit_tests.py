#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
97 - Unit tests of the CORE components of the evaluation protocol (no real data needed).

U1  inner_val_split: disjoint, together equal to the training portion, never touches the test fold,
    stratified, identical when re-run, a different split for every fold.
U2  CLAP: the REAL ClapFeatureExtractor on a 28 s clip.
    (a) calling the processor without a seed (once for the whole batch) gives different results between two
        calls ⇒ the reason why the CLAP preprocessing must be seeded;
    (b) `extract_clap_batch` gives identical embeddings in two calls, and
        does not depend on the batch size;
    (c) does not depend on the clip position / population (seeded from the clip content): removing a clip
        leaves the embeddings of the other clips unchanged;
    (d) the global np.random state of the caller is restored.
U3  select_alpha_inner: α is unchanged when the labels of the test fold are shuffled
    (shows that α does not read the labels of the test fold).
U4  FoldCache: a cache with a mismatched signature (other population, other CV protocol) is rejected.

Run:  uv run python 97_unit_tests.py
"""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "mer"))
sys.path.insert(0, HERE)
os.chdir(os.path.join(HERE, "mer"))

FAILS = []


def check(cond, msg):
    print(("  ✓ " if cond else "  ✗ ") + msg)
    if not cond:
        FAILS.append(msg)


def u1():
    print("U1 inner_val_split")
    from sklearn.model_selection import StratifiedKFold
    from utils.repro import inner_val_split
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(5), [166, 158, 197, 181, 155])  # the class distribution of the 857 clips
    rng.shuffle(y)
    seen = []
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        fit, iv = inner_val_split(tr, y, fold)
        fit2, iv2 = inner_val_split(tr, y, fold)
        check(len(np.intersect1d(fit, iv)) == 0, "fold %d: fit ∩ val = ∅" % fold)
        check(np.array_equal(np.sort(np.concatenate([fit, iv])), np.sort(tr)), "fold %d: fit ∪ val = train" % fold)
        check(len(np.intersect1d(np.concatenate([fit, iv]), te)) == 0, "fold %d: does not touch the test fold" % fold)
        check(np.array_equal(fit, fit2) and np.array_equal(iv, iv2), "fold %d: identical when re-run" % fold)
        p_tr = np.bincount(y[tr], minlength=5) / len(tr)
        p_iv = np.bincount(y[iv], minlength=5) / len(iv)
        check(np.abs(p_tr - p_iv).max() < 0.02, "fold %d: stratified (class proportion difference %.3f)" % (fold, np.abs(p_tr - p_iv).max()))
        check(abs(len(iv) / len(tr) - 0.15) < 0.01, "fold %d: |val| = %d (%.1f%% of the training portion)" % (fold, len(iv), 100 * len(iv) / len(tr)))
        seen.append(tuple(iv[:10]))
    check(len(set(seen)) == len(seen), "a different split for every fold")


def u2():
    print("U2 deterministic CLAP")
    import torch
    from smoke import fakes
    import feature_extraction.clap_extractor as ce

    sr = 22050
    rng = np.random.default_rng(1)
    X = (0.1 * rng.standard_normal((6, 28 * sr))).astype(np.float32)

    # (a) processor called without a seed: once for the whole batch
    import librosa
    fe = fakes.FakeClapProcessor()
    wav48 = [librosa.resample(x, orig_sr=sr, target_sr=48000) for x in X]
    np.random.seed(None)
    a1 = fe(audio=wav48, sampling_rate=48000)["input_features"].numpy()
    a2 = fe(audio=wav48, sampling_rate=48000)["input_features"].numpy()
    check(not np.array_equal(a1, a2), "no seed: two calls give DIFFERENT input_features (CLAP randomness)")

    # (b) extract_clap_batch, fake model, real processor
    torch.manual_seed(0)
    model = fakes.FakeClapModel().eval()
    ce._get_clap = lambda model_name=None: (model, fe)
    e1 = ce.extract_clap_batch(X, sr=sr, batch_size=4)
    np.random.seed(12345)  # different global random state ⇒ must still be identical
    e2 = ce.extract_clap_batch(X, sr=sr, batch_size=4)
    e3 = ce.extract_clap_batch(X, sr=sr, batch_size=1)
    check(np.array_equal(e1, e2), "two extractions identical")
    check(np.allclose(e1, e3, atol=1e-5), "independent of the batch size (4 vs 1), maximum difference %.2e" % np.abs(e1 - e3).max())
    # (c) seeded from the clip content: removing the first clip (like a clip removed by the RMS filter, or a change of population
    #     857 → 732) leaves the embeddings of the other clips unchanged
    e4 = ce.extract_clap_batch(X[1:], sr=sr, batch_size=1)
    check(np.array_equal(e3[1:], e4), "independent of position / population (first clip removed), maximum difference %.2e" % np.abs(e3[1:] - e4).max())
    # (d) the global np.random state of the caller is not disturbed
    np.random.seed(7); r0 = np.random.rand()
    np.random.seed(7); ce.extract_clap_batch(X[:2], sr=sr, batch_size=2); r1 = np.random.rand()
    check(r0 == r1, "global np.random state restored after extraction")


def u3():
    print("U3 α does not read the labels of the test fold")
    from sklearn.svm import SVC
    from utils.repro import select_alpha_inner
    rng = np.random.default_rng(2)
    n = 300
    y = np.repeat(np.arange(5), n // 5)
    A = rng.standard_normal((n, 20)) + y[:, None] * 0.3
    B = rng.standard_normal((n, 10)) + y[:, None] * 0.2
    te = np.arange(0, n, 5)
    tr = np.setdiff1d(np.arange(n), te)
    mk = lambda: SVC(kernel="rbf", C=5, gamma="scale", class_weight="balanced", probability=True, random_state=42)
    a1 = select_alpha_inner([A], [B], y, tr, 0, mk)
    y2 = y.copy()
    y2[te] = rng.permutation(y2[te])          # shuffle the labels of the test fold
    A_t, B_t = A.copy(), B.copy()
    A_t[te] = rng.standard_normal(A_t[te].shape)  # and the features of the test fold too
    a2 = select_alpha_inner([A_t], [B_t], y2, tr, 0, mk)
    check(a1 == a2, "α = %.2f unchanged when the labels + features of the test fold change" % a1[0])


def u4():
    print("U4 FoldCache rejects a cache with a mismatched signature")
    from utils.fold_cache import FoldCache
    d = tempfile.mkdtemp()
    sig = dict(approach="EX", n_folds=5, n_repeats=5, seed=42, n_samples=857)
    old = dict(sig, n_samples=903)
    with open(os.path.join(d, "t_fold001.json"), "w") as fh:
        json.dump({"signature": old, "metrics": {}, "y_true": [], "y_pred": [], "history": {}}, fh)
    c = FoldCache(cache_dir=d, tag="t", signature=sig)
    check(c.load(0) is None, "cache of another population (903 vs 857) is not loaded")
    c.save(0, {"accuracy": 0.5}, [0], [0])
    check(c.load(0) is not None, "cache with the right signature is reloaded")


if __name__ == "__main__":
    for f in (u1, u2, u3, u4):
        f()
    print("\n%s" % ("ALL PASSED" if not FAILS else "%d checks FAILED" % len(FAILS)))
    sys.exit(1 if FAILS else 0)
