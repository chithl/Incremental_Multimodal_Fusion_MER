"""
Evaluation Metrics Module.
Computes: accuracy, F1 (weighted & macro), confusion matrix,
          classification report.

Ref: Panda et al. (2012, 2015) use the F-measure on MIREX.
     MoodNet (Bhattacharya, 2018) uses the F1-score.
"""

import numpy as np
import logging
from typing import Dict, List, Optional

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import EMOTION_LABELS, NUM_CLASSES, get_label_name

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict:
    """
    Computes all metrics for 1 fold or the whole dataset.

    Args:
        y_true: ground truth labels (integer, 0-indexed)
        y_pred: predicted labels (integer, 0-indexed)

    Returns:
        Dictionary with all metrics:
        {
            "accuracy": float,
            "f1_weighted": float,
            "f1_macro": float,
            "f1_per_class": dict,
            "confusion_matrix": np.ndarray,
        }
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = accuracy_score(y_true, y_pred)
    f1_w = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_m = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_per = f1_score(y_true, y_pred, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    # F1 per class with the emotion names
    f1_per_class = {}
    for i, score in enumerate(f1_per):
        # label_name = EMOTION_LABELS.get(i + 1, f"Class_{i}")
        label_name = get_label_name(i)
        f1_per_class[label_name] = round(score, 4)

    return {
        "accuracy": acc,
        "f1_weighted": f1_w,
        "f1_macro": f1_m,
        "f1_per_class": f1_per_class,
        "confusion_matrix": cm,
    }


# def print_classification_report(
#     y_true: np.ndarray,
#     y_pred: np.ndarray,
#     model_name: str = ""
# ) -> str:
#     """
#     Prints a detailed classification report (precision, recall, F1 per class).

#     Args:
#         y_true: ground truth labels
#         y_pred: predicted labels
#         model_name: model name to display

#     Returns:
#         Classification report string
#     """
#     target_names = [EMOTION_LABELS.get(i + 1, f"Class_{i}") for i in range(NUM_CLASSES)]

#     report = classification_report(
#         y_true, y_pred,
#         target_names=target_names,
#         zero_division=0
#     )

#     if model_name:
#         header = f"\nClassification Report: {model_name}"
#         logger.info(header)
#     logger.info(f"\n{report}")

#     return report

def print_classification_report(y_true, y_pred, model_name):
    # 1. All labels that actually occur in the true and predicted labels
    unique_labels = np.unique(np.concatenate([y_true, y_pred]))
    
    # 2. Matching list of label names
    # EMOTION_LABELS is a dict: {1: "Dynamic", 2: "Happy", ...}
    target_names = []
    for label in unique_labels:
        # Labels in y_true/y_pred are 0-indexed (0, 1, 2, 3, 4)
        # The EMOTION_LABELS dictionary is 1-indexed (1, 2, 3, 4, 5)
        # label + 1 matches the dict keys
        label_key = int(label) + 1
        name = EMOTION_LABELS.get(label_key, f"Class_{label}")
        target_names.append(name)

    # 3. Report with an explicit labels argument
    report = classification_report(
        y_true, 
        y_pred,
        labels=unique_labels,    # sklearn only looks at the labels present
        target_names=target_names,
        zero_division=0
    )
    
    logger.info(f"\n--- Classification Report: {model_name} ---\n{report}")
    
    
def print_confusion_matrix(
    cm: np.ndarray,
    model_name: str = ""
) -> None:
    """
    Prints the confusion matrix as text.

    Args:
        cm: confusion matrix array
        model_name: model name
    """
    labels = [EMOTION_LABELS.get(i + 1, f"C{i}") for i in range(cm.shape[0])]

    header = f"Confusion Matrix: {model_name}" if model_name else "Confusion Matrix"
    logger.info(f"\n{header}")

    # Header row
    header_str = f"{'':>12}" + "".join(f"{l:>10}" for l in labels)
    logger.info(header_str)

    for i, row in enumerate(cm):
        row_str = f"{labels[i]:>12}" + "".join(f"{val:>10}" for val in row)
        logger.info(row_str)


def summarize_cv_results(results: Dict) -> str:
    """
    Builds a summary of the cross-validation results for reporting.

    Args:
        results: dictionary from run_kfold_cv()

    Returns:
        Summary string
    """
    model_name = results["model_name"]
    condition = results["condition"]
    mean = results["mean_metrics"]

    summary_lines = [
        f"\n{'='*60}",
        f"MODEL: {model_name} | CONDITION: {condition}",
        f"{'='*60}",
        f"Accuracy:    {mean['accuracy_mean']:.4f} ± {mean['accuracy_std']:.4f}",
        f"F1 Weighted: {mean['f1_weighted_mean']:.4f} ± {mean['f1_weighted_std']:.4f}",
        f"F1 Macro:    {mean['f1_macro_mean']:.4f} ± {mean['f1_macro_std']:.4f}",
    ]

    # F1 per class (mean over folds)
    fold_results = results["fold_results"]
    if fold_results and "f1_per_class" in fold_results[0]:
        summary_lines.append(f"\nF1 per class (mean across folds):")
        class_names = fold_results[0]["f1_per_class"].keys()
        for cls_name in class_names:
            values = [fr["f1_per_class"][cls_name] for fr in fold_results]
            # sample std (ddof=1) — consistent with aggregate_fold_results()
            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            summary_lines.append(
                f"  {cls_name:>12}: {np.mean(values):.4f} ± {std:.4f}"
            )

    # Pooled confusion matrix
    all_y_true = np.array(results["all_y_true"])
    all_y_pred = np.array(results["all_y_pred"])
    overall_metrics = compute_all_metrics(all_y_true, all_y_pred)

    summary_lines.append(f"\nOverall Confusion Matrix (aggregated across all folds):")
    print_confusion_matrix(overall_metrics["confusion_matrix"], model_name)

    summary = "\n".join(summary_lines)
    logger.info(summary)
    return summary


def compare_conditions(
    baseline_results: Dict,
    augmented_results: Dict
) -> str:
    """
    Compares the results of 2 conditions (Baseline vs Augmented).

    Args:
        baseline_results: results of run_kfold_cv() for Baseline
        augmented_results: results of run_kfold_cv() for Augmented

    Returns:
        Comparison string
    """
    model_name = baseline_results["model_name"]
    b_mean = baseline_results["mean_metrics"]
    a_mean = augmented_results["mean_metrics"]

    comparison_lines = [
        f"\n{'='*60}",
        f"BASELINE vs AUGMENTED COMPARISON: {model_name}",
        f"{'='*60}",
        f"{'Metric':<20} {'Baseline':>18} {'Augmented':>18} {'Δ':>10}",
        f"{'-'*66}",
    ]

    for metric in ["accuracy", "f1_weighted", "f1_macro"]:
        b_val = b_mean[f"{metric}_mean"]
        b_std = b_mean[f"{metric}_std"]
        a_val = a_mean[f"{metric}_mean"]
        a_std = a_mean[f"{metric}_std"]
        delta = a_val - b_val

        comparison_lines.append(
            f"{metric:<20} {b_val:.4f}±{b_std:.4f}  "
            f"{a_val:.4f}±{a_std:.4f}  "
            f"{delta:>+.4f}"
        )

    comparison = "\n".join(comparison_lines)
    logger.info(comparison)
    return comparison


if __name__ == "__main__":
    # Test with dummy data
    np.random.seed(42)
    y_true = np.random.randint(0, 5, 100)
    y_pred = np.random.randint(0, 5, 100)

    metrics = compute_all_metrics(y_true, y_pred)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 Weighted: {metrics['f1_weighted']:.4f}")
    print(f"F1 Macro: {metrics['f1_macro']:.4f}")
    print(f"F1 per class: {metrics['f1_per_class']}")

    print_classification_report(y_true, y_pred, "Dummy Model")
    print_confusion_matrix(metrics['confusion_matrix'], "Dummy Model")

    print("\nEvaluation metrics module loaded successfully.")
