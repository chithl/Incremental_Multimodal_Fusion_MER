"""
Reproducibility: fixes the seed of every source of randomness, and draws the validation split inside each fold.

  - Fixed seeds for random / NumPy / TensorFlow / PyTorch before every fold.
  - The test fold is never used to choose anything: early stopping, epoch selection and α of weighted
    fusion all use a validation split taken from the training portion of the fold.

Use inside a fold:
    from utils.repro import set_global_seed, inner_val_split
    set_global_seed(RANDOM_SEED + fold_idx)
    fit_idx, val_idx = inner_val_split(tr_idx, y_labels, fold_idx)
    # neural model: fit on fit_idx, validation_data = val_idx, evaluated on the test fold
"""

import os
import random

import numpy as np

from configs.config import RANDOM_SEED, INNER_VAL_FRACTION


def set_global_seed(seed: int = RANDOM_SEED, deterministic: bool = True) -> None:
    """Seeds Python, NumPy, TensorFlow and PyTorch (if installed).

    deterministic=True also enables the deterministic mode of TensorFlow
    (`enable_op_determinism`) and cuDNN. Some GPU ops without a deterministic version
    raise an error; the function then only logs a warning and keeps the seeds.
    """
    # Escape hatch: some TF GPU ops have no deterministic version and raise an error at run time.
    # In that case set MER_DETERMINISTIC=0 (seeds are kept) and note it in the run log.
    if os.environ.get("MER_DETERMINISTIC", "1") == "0":
        deterministic = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
        if deterministic:
            try:
                tf.config.experimental.enable_op_determinism()
            except Exception:  # pragma: no cover - depends on the TF version
                pass
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def inner_val_split(tr_idx, y, fold_idx: int, frac: float = INNER_VAL_FRACTION,
                    seed: int = RANDOM_SEED):
    """Stratified split of a fraction `frac` of the TRAINING PORTION as the validation set.

    Args:
        tr_idx:   training sample indices of the outer fold (int array)
        y:        labels of the WHOLE set (only y[tr_idx] is read)
        fold_idx: index of the outer fold, so that every fold gets a different split
                  that is identical when re-run
    Returns:
        (fit_idx, val_idx): two index arrays within tr_idx, disjoint, together = tr_idx.
        The test fold is never in either array.
    """
    from sklearn.model_selection import train_test_split
    tr_idx = np.asarray(tr_idx)
    y_tr = np.asarray(y)[tr_idx]
    fit_idx, val_idx = train_test_split(
        tr_idx, test_size=frac, stratify=y_tr, random_state=seed + 1000 + int(fold_idx),
    )
    return np.sort(fit_idx), np.sort(val_idx)


def inner_val_positions(y_tr, fold_idx: int, frac: float = INNER_VAL_FRACTION,
                        seed: int = RANDOM_SEED):
    """Like `inner_val_split` but takes the labels of the ALREADY SLICED training portion and returns POSITIONS
    (0..len(y_tr)-1). Used when the script already has X_tr = X[tr_idx]."""
    pos = np.arange(len(y_tr))
    y_full = np.asarray(y_tr)
    return inner_val_split(pos, y_full, fold_idx, frac=frac, seed=seed)


def protocol_stats() -> dict:
    """Description of the evaluation protocol, written to run_meta of the result JSON."""
    return {
        "inner_val_fraction": INNER_VAL_FRACTION,
        "model_selection_on": "inner validation split of the training portion",
        "seed_policy": "global seed RANDOM_SEED + fold_idx before each fold",
        "deterministic": os.environ.get("MER_DETERMINISTIC", "1") != "0",
        "library_versions": library_versions(),
    }


def library_versions() -> dict:
    """Versions of the libraries that affect the numbers (written to every result file)."""
    import importlib
    out = {}
    for name in ("numpy", "scipy", "sklearn", "librosa", "torch", "tensorflow", "transformers"):
        try:
            out[name] = importlib.import_module(name).__version__
        except Exception:
            out[name] = None
    return out


ALPHA_GRID = np.arange(0.10, 1.00, 0.05)  # α grid: 0.10 → 0.95, step 0.05


def select_alpha_inner(branch1, branch2, y, train_idx, fold_idx, make_clf):
    """Searches α of weighted fusion on the validation split INSIDE the training portion.

    α is never searched on the test fold. Here:
      1. (fit_idx, iv_idx) are drawn from train_idx with `inner_val_split`;
      2. for every feature matrix of a branch: StandardScaler + SVM fitted on fit_idx,
         probabilities on iv_idx; a branch with several matrices takes the mean of the probabilities
         (exactly as the branch is combined at test time, e.g. E20 averages MERT and CLAP);
      3. α = argmax of the accuracy of  α·p1 + (1−α)·p2  on iv_idx, with the same grid and the same
         tie-breaking (first value that reaches the maximum, default 0.7).
    The caller applies this α to the test probabilities of the SVMs fitted on the WHOLE train_idx.

    Args:
        branch1, branch2: lists of feature arrays (n_samples_all, d), indexed like y
        y:                labels of the whole set
        make_clf:         function without arguments that returns a classifier with predict_proba
    Returns:
        (alpha, inner_val_accuracy, n_inner_val)
    """
    from sklearn.preprocessing import StandardScaler
    y = np.asarray(y)
    fit_idx, iv_idx = inner_val_split(train_idx, y, fold_idx)

    def _proba(mats):
        ps = []
        for X in mats:
            sc = StandardScaler()
            a = sc.fit_transform(X[fit_idx])
            b = sc.transform(X[iv_idx])
            clf = make_clf()
            clf.fit(a, y[fit_idx])
            ps.append(clf.predict_proba(b))
        return np.mean(ps, axis=0)

    p1, p2 = _proba(branch1), _proba(branch2)
    y_iv = y[iv_idx]
    best_acc, best_a = -1.0, 0.7
    for a in ALPHA_GRID:
        acc = ((a * p1 + (1.0 - a) * p2).argmax(axis=1) == y_iv).mean()
        if acc > best_acc:
            best_acc, best_a = acc, float(a)
    return best_a, float(best_acc), int(len(iv_idx))
