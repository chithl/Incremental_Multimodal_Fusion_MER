"""
Result Utilities.
Shared functions to aggregate, serialize and visualize the results of every configuration.
"""

import os
import json
import numpy as np
import logging
from datetime import datetime
from typing import Dict, List, Optional

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import RESULTS_DIR
from evaluation.metrics import compute_all_metrics, print_classification_report
from evaluation.visualization import (
    plot_all_fold_curves,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_cv_boxplot,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def aggregate_fold_results(fold_results: List[Dict]) -> Dict:
    """
    Computes the mean ± std of the metrics over the folds.
    Excludes confusion_matrix (np.ndarray) and f1_per_class (dict) automatically.

    Args:
        fold_results: list of dicts, each the output of compute_all_metrics()

    std is the **sample std (ddof=1)** — the usual estimate of the population standard deviation,
    as reported in `mean ± std` over k folds. With 1 fold, std = 0.0 (ddof=1 would give nan).

    Returns:
        mean_metrics dict, for example:
        {"accuracy_mean": 0.72, "accuracy_std": 0.03, "f1_weighted_mean": 0.71, ...}
    """
    if not fold_results:
        return {}

    metric_names = [k for k in fold_results[0].keys() if k != "confusion_matrix"]
    mean_metrics = {}

    for m in metric_names:
        vals = [fr[m] for fr in fold_results]
        # Skip dict values (e.g. f1_per_class)
        if isinstance(vals[0], dict):
            continue
        mean_metrics[f"{m}_mean"] = float(np.mean(vals))
        mean_metrics[f"{m}_std"] = (
            float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        )

    return mean_metrics


def build_result_entry(
    model_name: str,
    condition: str,
    fold_results: List[Dict],
    mean_metrics: Dict,
    all_y_true: List,
    all_y_pred: List,
    all_histories: List[Dict],
    training_time_seconds: float
) -> Dict:
    """
    Builds the standard result dict of 1 model-condition combination.
    Used in memory (all_results[result_key]).

    Returns:
        Dict with all the data needed for visualization and serialization.
    """
    return {
        "model_name": model_name,
        "condition": condition,
        "fold_results": fold_results,
        "mean_metrics": mean_metrics,
        "all_y_true": all_y_true,
        "all_y_pred": all_y_pred,
        "all_histories": all_histories,
        "training_time_seconds": training_time_seconds,
    }


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def serialize_and_save_results(
    all_results: Dict,
    approach_name: str,
    timestamp: str,
    extra_data: Dict = None,
    results_dir: str = RESULTS_DIR,
    filename: str = None,
) -> str:
    """
    Serializes the results of all_results (in memory) to a JSON file.
    Converts every numpy type to a native Python type.

    JSON schema for each model-condition:
        mean_metrics (spread), model_name, condition,
        all_y_true, all_y_pred, confusion_matrix,
        fold_accuracies, fold_f1_weighted, fold_f1_macro,
        fold_metrics (per-fold detail), fold_confusion_matrices,
        all_histories (epoch-level), f1_per_class_mean,
        training_time_seconds

    Args:
        all_results: dict {result_key: result_entry} from the configuration runner
        approach_name: "E3", "E5", etc.
        timestamp: timestamp string (YYYYMMDD_HHMMSS)
        extra_data: additional data (e.g. dataset_stats for E6)
        results_dir: directory of the JSON

    Returns:
        Path of the saved JSON file
    """
    os.makedirs(results_dir, exist_ok=True)

    results_summary = {}
    for key, result in all_results.items():
        y_true_arr = np.array(result["all_y_true"])
        y_pred_arr = np.array(result["all_y_pred"])
        overall_cm = compute_all_metrics(y_true_arr, y_pred_arr)["confusion_matrix"]
        fold_rs = result["fold_results"]

        # F1 per class mean
        f1_per_class_mean = {}
        if fold_rs and "f1_per_class" in fold_rs[0]:
            for cls_name in fold_rs[0]["f1_per_class"]:
                vals = [fr["f1_per_class"][cls_name] for fr in fold_rs]
                f1_per_class_mean[cls_name] = float(np.mean(vals))

        # fold_metrics: per-fold scalar metrics (for the boxplot)
        fold_metrics_serialized = []
        for fr in fold_rs:
            entry = {}
            for k, v in fr.items():
                if k == "confusion_matrix":
                    continue
                elif isinstance(v, dict):
                    entry[k] = {ck: float(cv) for ck, cv in v.items()}
                else:
                    entry[k] = float(v)
            fold_metrics_serialized.append(entry)

        # fold_confusion_matrices: per-fold CM
        fold_cms = [
            fr["confusion_matrix"].tolist()
            for fr in fold_rs
            if "confusion_matrix" in fr
        ]

        # all_histories: per-fold epoch-level training history
        all_histories_serialized = [
            {k: [float(v) for v in vals] for k, vals in h.items()}
            for h in result["all_histories"]
        ]

        results_summary[key] = {
            **result["mean_metrics"],
            "model_name": result["model_name"],
            "condition": result["condition"],
            "all_y_true": result["all_y_true"],
            "all_y_pred": result["all_y_pred"],
            "confusion_matrix": overall_cm.tolist(),
            "fold_accuracies": [float(fr["accuracy"]) for fr in fold_rs],
            "fold_f1_weighted": [float(fr["f1_weighted"]) for fr in fold_rs],
            "fold_f1_macro": [float(fr["f1_macro"]) for fr in fold_rs],
            "fold_metrics": fold_metrics_serialized,
            "fold_confusion_matrices": fold_cms,
            "all_histories": all_histories_serialized,
            "f1_per_class_mean": f1_per_class_mean,
            "training_time_seconds": result.get("training_time_seconds"),
        }

    # Run metadata — the JSON file describes itself, independently of its file name.
    # This block is enough to rebuild every plot.
    results_summary["run_meta"] = {
        "approach_name": approach_name,
        "timestamp": timestamp,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "model_keys": list(all_results.keys()),
        "n_models": len(all_results),
        "n_folds_recorded": len(next(iter(all_results.values()))["fold_results"])
        if all_results else 0,
    }
    # every result file stores the protocol description and the library versions
    from utils.repro import protocol_stats
    results_summary["run_meta"].update(protocol_stats())

    # Add extra_data if given (e.g. dataset_stats for E6)
    if extra_data:
        for k, v in extra_data.items():
            results_summary[k] = v

    results_file = os.path.join(
        results_dir, filename or f"{approach_name}_results_{timestamp}.json"
    )
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2, cls=_NumpyEncoder)

    logger.info(f"Results saved: {results_file}")
    return results_file


def save_partial_results(
    all_results: Dict,
    approach_name: str,
    timestamp: str,
    results_dir: str = RESULTS_DIR,
) -> Optional[str]:
    """
    Writes a temporary JSON after each model-condition finishes.

    Why: `serialize_and_save_results()` runs only at the END of the configuration function.
    If a session is cut in the middle (Kaggle session limits), every
    model already trained would otherwise lose its results.

    The file is `{approach_name}_partial.json`, overwritten at every call, next to
    the final result file. When the configuration runs to the end, the complete `_results_` file
    is the reference; the partial file is used only when a run is interrupted.

    Never breaks the run: every write error is caught and only logged as a warning.
    """
    try:
        if not all_results:
            return None
        path = serialize_and_save_results(
            all_results=all_results,
            approach_name=approach_name,
            timestamp=timestamp,
            extra_data={"partial": True, "models_done": list(all_results.keys())},
            results_dir=results_dir,
            filename=f"{approach_name}_partial.json",
        )
        logger.info(f"  [partial] saved {len(all_results)} model-conditions → {path}")
        return path
    except Exception as e:  # noqa: BLE001 — a file write error must not break the run
        logger.warning(f"  [partial] cannot write the temporary results: {e}")
        return None


def visualize_after_training(
    all_histories: List[Dict],
    all_y_true: List,
    all_y_pred: List,
    result_key: str
) -> None:
    """
    Runs the visualization after 1 model-condition combination is trained.
    Includes: learning curves, confusion matrix, classification report.

    Args:
        all_histories: list of history dicts (per fold)
        all_y_true: aggregated ground truth labels
        all_y_pred: aggregated predictions
        result_key: model_condition name (e.g. "FC_VGGish_baseline")
    """
    plot_all_fold_curves(all_histories, result_key)

    overall_cm = compute_all_metrics(
        np.array(all_y_true), np.array(all_y_pred)
    )["confusion_matrix"]
    plot_confusion_matrix(overall_cm, result_key)

    print_classification_report(
        np.array(all_y_true), np.array(all_y_pred), result_key
    )


def visualize_comparison(
    all_results: Dict,
    model_names: List[str],
    compare_fn=None
) -> None:
    """
    Runs the comparison plots between models once the whole configuration has finished.
    Includes: baseline vs augmented comparison, bar chart, boxplot.

    Args:
        all_results: dict {result_key: result_entry}
        model_names: list of model names (e.g. ["FC_VGGish", "CNN2D_VGGish", "LSTM_VGGish"])
        compare_fn: compare_conditions function (optional, imported from evaluation.metrics)
    """
    # Baseline vs augmented for every model
    if compare_fn is not None:
        for model_name in model_names:
            b_key = f"{model_name}_baseline"
            a_key = f"{model_name}_augmented"
            if b_key in all_results and a_key in all_results:
                compare_fn(all_results[b_key], all_results[a_key])

    # Bar chart + Boxplot
    results_list = list(all_results.values())
    plot_model_comparison(results_list, metric="f1_weighted")
    plot_model_comparison(results_list, metric="accuracy")
    plot_cv_boxplot(results_list, metric="f1_weighted")
    plot_cv_boxplot(results_list, metric="accuracy")
