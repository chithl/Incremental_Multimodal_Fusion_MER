"""
PER-FOLD result cache — for configurations where one fold takes tens of minutes.

Problem: `save_partial_results()` writes only after each model-condition. For a configuration
like E15 (a single model, 25 folds × 49 min = 20.4 hours) it does not help:
a session cut at fold 15 loses all 14 earlier folds.

This cache writes the result as soon as each fold finishes. On a re-run, folds already present
are loaded from disk and skipped, so a long configuration can be split over several sessions.

Protection against misuse: every cache file carries a *signature* with the configuration, CV protocol
(n_folds × n_repeats), seed and number of samples. If any of these changes, the old cache
is treated as invalid and the fold is run again — results of two different
protocols are never mixed.

On Kaggle, `/kaggle/working` is wiped between two runs, so the cache must
be saved (Save Version) and added back as an input. Hence the separation:
  - `cache_dir`  — where it WRITES (must be in /kaggle/working)
  - `read_dirs`  — extra READ-ONLY locations (datasets in /kaggle/input)

Usage:
    cache = FoldCache(
        cache_dir=os.path.join(CHECKPOINT_DIR, "E15"),
        tag="supcon",
        signature=dict(approach="E15", n_folds=5, n_repeats=5,
                       seed=RANDOM_SEED, n_samples=len(y_labels)),
        read_dirs=[...],          # optional
    )

    for fold, (tr, va) in enumerate(skf.split(X, y)):
        hit = cache.load(fold)
        if hit:
            fold_results.append(hit["metrics"]); ...
            continue
        ...  # train
        cache.save(fold, metrics=fm, y_true=y_va, y_pred=y_pred, history=hist)
"""

import os
import json
import glob
import logging

import numpy as np

logger = logging.getLogger(__name__)


class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


class FoldCache:
    def __init__(self, cache_dir, tag, signature, read_dirs=None, enabled=True):
        self.cache_dir = cache_dir
        self.tag = tag
        self.signature = dict(signature)
        self.read_dirs = [d for d in (read_dirs or []) if d and os.path.isdir(d)]
        self.enabled = enabled
        if self.enabled:
            os.makedirs(cache_dir, exist_ok=True)

    # ── internal ────────────────────────────────────────────────
    def _name(self, fold):
        return f"{self.tag}_fold{fold + 1:03d}.json"

    def _candidates(self, fold):
        """Paths that may hold this fold: the write directory first, then the read directories."""
        paths = [os.path.join(self.cache_dir, self._name(fold))]
        for d in self.read_dirs:
            paths.append(os.path.join(d, self._name(fold)))
            # an uploaded dataset may add a nesting level — search recursively
            paths.extend(sorted(glob.glob(os.path.join(d, "**", self._name(fold)),
                                          recursive=True)))
        return paths

    def _valid(self, data, path):
        sig = data.get("signature", {})
        if sig != self.signature:
            diff = {k: (sig.get(k), v) for k, v in self.signature.items() if sig.get(k) != v}
            logger.warning(
                f"  [fold-cache] SKIPPED {os.path.basename(path)} — signature mismatch: {diff}"
            )
            return False
        return True

    # ── API ───────────────────────────────────────────────────
    def load(self, fold):
        """Returns a dict {metrics, y_true, y_pred, history} if a valid cache exists."""
        if not self.enabled:
            return None
        for path in self._candidates(fold):
            if not os.path.isfile(path):
                continue
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:  # corrupted file (e.g. killed while writing)
                logger.warning(f"  [fold-cache] cannot read {path}: {e}")
                continue
            if not self._valid(data, path):
                continue
            logger.info(f"  [fold-cache] fold {fold + 1} loaded from the cache ({os.path.dirname(path)})")
            # save() stores confusion_matrix apart from metrics to avoid nested ndarrays,
            # so it must be put back in its original place. Without this step a fold loaded from
            # the cache would have no confusion_matrix, and serialize_and_save_results
            # would write empty fold_confusion_matrices.
            metrics = dict(data["metrics"])
            cm = data.get("confusion_matrix")
            if cm is not None:
                metrics["confusion_matrix"] = np.asarray(cm)
            return {
                "metrics": metrics,
                "y_true": data["y_true"],
                "y_pred": data["y_pred"],
                "history": data.get("history") or {},
            }
        return None

    def save(self, fold, metrics, y_true, y_pred, history=None):
        """Writes the result of 1 fold. A write error never breaks the run."""
        if not self.enabled:
            return None
        path = os.path.join(self.cache_dir, self._name(fold))
        tmp = path + ".tmp"
        try:
            payload = {
                "signature": self.signature,
                "fold": fold,
                "metrics": {k: v for k, v in metrics.items() if k != "confusion_matrix"},
                "confusion_matrix": metrics.get("confusion_matrix"),
                "y_true": list(y_true),
                "y_pred": list(y_pred),
                "history": history or {},
            }
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, cls=_Enc)
            os.replace(tmp, path)   # atomic write — never leaves a partial file
            logger.info(f"  [fold-cache] saved fold {fold + 1} → {path}")
            return path
        except Exception as e:  # noqa: BLE001
            logger.warning(f"  [fold-cache] cannot save fold {fold + 1}: {e}")
            return None

    def done_folds(self, n_total):
        """List of folds (0-indexed) with a valid cache."""
        return [f for f in range(n_total) if self.load_quiet(f)]

    def load_quiet(self, fold):
        """Like load() but without logging — used for counting."""
        lvl = logger.level
        logger.setLevel(logging.ERROR)
        try:
            return self.load(fold) is not None
        finally:
            logger.setLevel(lvl)
