"""
Builds the cross-validation splitter shared by every configuration.

Goal: every configuration sets up CV the same way, so that results are comparable
across configurations, and the protocol (5-fold ↔ 10-fold, number of
repetitions) changes through command-line arguments instead of edits in every file.

Properties that matter for reporting:
  - n_repeats=1 builds exactly `StratifiedKFold(shuffle=True, random_state=seed)`
    (the partition of a single 5-fold run).
  - n_repeats>1 builds `RepeatedStratifiedKFold` with the same seed, and **its first
    repetition is identical to the single run with the same seed**. So a job with n_repeats=N gives
    both estimates: folds [0:n_folds] are the single run, all folds the repeated run — on
    the same features, so the difference between the two comes only from the CV protocol
    and not from feature-extraction noise between two runs.
"""

from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

from configs.config import N_FOLDS, RANDOM_SEED


def make_cv(n_folds: int = N_FOLDS, n_repeats: int = 1, seed: int = RANDOM_SEED):
    """
    Builds the cross-validation splitter.

    Args:
        n_folds:   folds per repetition (5 or 10)
        n_repeats: number of CV repetitions (1 = single run, >1 = RepeatedStratifiedKFold)
        seed:      random_state, default RANDOM_SEED=42

    Returns:
        (splitter, n_total_folds, cv_desc)
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if n_repeats < 1:
        raise ValueError(f"n_repeats must be >= 1, got {n_repeats}")

    n_total_folds = n_folds * n_repeats
    if n_repeats > 1:
        splitter = RepeatedStratifiedKFold(
            n_splits=n_folds, n_repeats=n_repeats, random_state=seed,
        )
        cv_desc = f"RepeatedStratifiedKFold {n_folds}×{n_repeats}={n_total_folds} folds"
    else:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        cv_desc = f"StratifiedKFold {n_folds}-fold"
    return splitter, n_total_folds, cv_desc


def cv_stats(n_folds: int = N_FOLDS, n_repeats: int = 1) -> dict:
    """CV description block stored in dataset_stats / extra_data of the result JSON."""
    return {
        "n_folds": n_folds,
        "n_repeats": n_repeats,
        "n_total_folds": n_folds * n_repeats,
    }


def add_cv_args(parser):
    """Adds --n_folds and --n_repeats to an ArgumentParser."""
    parser.add_argument(
        "--n_folds", type=int, default=N_FOLDS,
        help=f"Folds per CV repetition (5 or 10). Default {N_FOLDS}.",
    )
    parser.add_argument(
        "--n_repeats", type=int, default=1,
        help="Number of CV repetitions (e.g. 5 → 5×5=25 folds; the paper uses 5). Default 1 (single run).",
    )
    return parser
