"""
Visualization Module.
Generates: learning curves, confusion matrix heatmaps,
           cross-validation comparison charts.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from typing import Dict, List, Optional

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import EMOTION_LABELS, NUM_CLASSES, RESULTS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Current output directory; overridden through set_run_dir()
_run_dir: str = None


def set_run_dir(path: str) -> None:
    """Sets the output directory of the current run (overrides the default RESULTS_DIR)."""
    global _run_dir
    _run_dir = path
    os.makedirs(path, exist_ok=True)
    logger.info(f"Output dir set to: {path}")


def ensure_output_dir() -> str:
    """Creates and returns the current output directory."""
    d = _run_dir if _run_dir else RESULTS_DIR
    os.makedirs(d, exist_ok=True)
    return d


def plot_learning_curves(
    history: dict,
    model_name: str,
    fold: int = None,
    save: bool = True
) -> None:
    """
    Plots the learning curves (loss and accuracy) of 1 training run.
    Each metric is written to its own figure.
    """
    _dir = ensure_output_dir()
    title_suffix = f" (Fold {fold + 1})" if fold is not None else ""
    fold_str = f"_fold{fold + 1}" if fold is not None else ""

    # --- Loss ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history['loss'], label='Train Loss', linewidth=1.5)
    ax.plot(history['val_loss'], label='Val Loss', linewidth=1.5)
    ax.set_title(f'{model_name} — Loss{title_suffix}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        filepath = os.path.join(_dir, f"learning_curve_loss_{model_name}{fold_str}.png")
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        logger.info(f"Learning curve (loss) saved: {filepath}")
    plt.close()

    # --- Accuracy ---
    acc_key = 'accuracy' if 'accuracy' in history else 'acc'
    val_acc_key = 'val_accuracy' if 'val_accuracy' in history else 'val_acc'

    if acc_key in history:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(history[acc_key], label='Train Accuracy', linewidth=1.5)
        ax.plot(history[val_acc_key], label='Val Accuracy', linewidth=1.5)
        ax.set_title(f'{model_name} — Accuracy{title_suffix}')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        if save:
            filepath = os.path.join(_dir, f"learning_curve_accuracy_{model_name}{fold_str}.png")
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            logger.info(f"Learning curve (accuracy) saved: {filepath}")
        plt.close()


def plot_all_fold_curves(
    all_histories: List[dict],
    model_name: str,
    save: bool = True
) -> None:
    """
    Plots the learning curves of all folds together.
    Each metric (loss, accuracy) is written to its own figure.
    """
    _dir = ensure_output_dir()
    colors = plt.cm.Set2(np.linspace(0, 1, len(all_histories)))

    if not all_histories:
        logger.warning(f"plot_all_fold_curves: all_histories is empty for {model_name}, skipped.")
        return

    # --- Loss (all folds) ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, history in enumerate(all_histories):
        ax.plot(history['loss'], color=colors[i], alpha=0.5, linewidth=1)
        ax.plot(history['val_loss'], color=colors[i], alpha=0.5, linewidth=1, linestyle='--')
    ax.set_title(f'{model_name} — Loss (all folds)')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.plot([], [], 'k-', label='Train')
    ax.plot([], [], 'k--', label='Val')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        filepath = os.path.join(_dir, f"all_folds_loss_{model_name}.png")
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        logger.info(f"All folds loss curve saved: {filepath}")
    plt.close()

    # --- Accuracy (all folds) ---
    acc_key = 'accuracy' if 'accuracy' in all_histories[0] else 'acc'
    val_acc_key = 'val_accuracy' if 'val_accuracy' in all_histories[0] else 'val_acc'

    if acc_key in all_histories[0]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for i, history in enumerate(all_histories):
            ax.plot(history[acc_key], color=colors[i], alpha=0.5, linewidth=1)
            ax.plot(history[val_acc_key], color=colors[i], alpha=0.5, linewidth=1, linestyle='--')
        ax.set_title(f'{model_name} — Accuracy (all folds)')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy')
        ax.plot([], [], 'k-', label='Train')
        ax.plot([], [], 'k--', label='Val')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        if save:
            filepath = os.path.join(_dir, f"all_folds_accuracy_{model_name}.png")
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            logger.info(f"All folds accuracy curve saved: {filepath}")
        plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    normalize: bool = True,
    save: bool = True
) -> None:
    """
    Plots the confusion matrix as a heatmap.
    """
    _dir = ensure_output_dir()

    labels = [EMOTION_LABELS.get(i + 1, f"C{i}") for i in range(cm.shape[0])]

    if normalize:
        cm_display = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2%'
        title = f'{model_name} — Confusion Matrix (Normalized)'
    else:
        cm_display = cm
        fmt = 'd'
        title = f'{model_name} — Confusion Matrix'

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        linewidths=0.5,
        linecolor='white',
        annot_kws={"size": 15}
    )
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('Predicted Labels', fontsize=12)
    ax.set_ylabel('Actual Labels', fontsize=12)
    plt.tight_layout()

    if save:
        norm_str = "_normalized" if normalize else ""
        filename = f"confusion_matrix_{model_name}{norm_str}.png"
        filepath = os.path.join(_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        logger.info(f"Confusion matrix saved: {filepath}")

    plt.close()


def _get_mean_metric(entry: Dict, key: str) -> float:
    """
    Reads an aggregated metric from a result entry, in either form:
      - in memory, from the configuration runner: entry['mean_metrics']['f1_weighted_mean']
      - serialized to JSON:                       entry['f1_weighted_mean']  (flat)
    So every plot can be rebuilt directly from the result JSON file.
    """
    mm = entry.get('mean_metrics')
    if isinstance(mm, dict) and key in mm:
        return float(mm[key])
    if key in entry:
        return float(entry[key])
    raise KeyError(
        f"'{key}' not found in the result entry "
        f"{entry.get('model_name', '?')} (neither in 'mean_metrics' nor as a flat key)"
    )


def _wrap_model_label(name: str, width: int = 14) -> str:
    """
    Breaks a model name into several lines at `_` so that horizontal x-axis labels do not
    overlap the neighbouring bar (e.g. `MobileNetV2_MelSpec` → `MobileNetV2` / `MelSpec`).

    Breaks only at `_`; a part longer than `width` stays on one line instead of
    being cut. Shared by the bar chart and the boxplot so that both figures match.
    """
    lines: List[str] = []
    current = ""
    for part in name.split('_'):
        candidate = f"{current}_{part}" if current else part
        if current and len(candidate) > width:
            lines.append(current)
            current = part
        else:
            current = candidate
    if current:
        lines.append(current)
    return '\n'.join(lines)


def plot_model_comparison(
    results_list: List[Dict],
    metric: str = "f1_weighted",
    save: bool = True
) -> None:
    """
    Plots a bar chart comparing the performance of the models.
    """
    _dir = ensure_output_dir()

    conditions = [r['condition'] for r in results_list]
    has_multiple_conditions = len(set(conditions)) > 1

    model_names = [r['model_name'] for r in results_list]
    means = [_get_mean_metric(r, f'{metric}_mean') for r in results_list]
    stds  = [_get_mean_metric(r, f'{metric}_std')  for r in results_list]

    _BASE_COLORS = {'baseline': '#4C72B0', 'augmented': '#55A868'}
    _TAB10 = plt.cm.tab10.colors
    _seen: dict = {}
    def _condition_color(c):
        if c in _BASE_COLORS:
            return _BASE_COLORS[c]
        if c not in _seen:
            _seen[c] = _TAB10[len(_seen) % len(_TAB10)]
        return _seen[c]
    colors = [_condition_color(c) for c in conditions]

    fig, ax = plt.subplots(figsize=(max(12, len(model_names) * 1.8), 7))
    bars = ax.bar(
        range(len(model_names)),
        means,
        yerr=stds,
        capsize=4,
        color=colors,
        edgecolor='white',
        linewidth=0.5,
        error_kw=dict(elinewidth=1.2, ecolor='#444444')
    )

    # Value labels placed ABOVE the top of the error bar — they cover neither the bar
    # nor the error bar (previously drawn inside the bar, hiding
    # the top of the bar and the lower half of the error bar).
    y_headroom = max(m + s for m, s in zip(means, stds))
    label_gap = max(0.012, y_headroom * 0.025)
    for bar, mean, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2.,
            bar.get_height() + std + label_gap * 0.35,
            f'{mean:.3f}',
            ha='center', va='bottom', fontsize=8.5,
            color='#222222', fontweight='bold'
        )

    ax.set_xticks(range(len(model_names)))
    # Adds the condition to the x-axis label when there are several conditions — otherwise two
    # bars with the same model name could only be told apart by colour.
    # Horizontal labels for readability; long names are broken at _ into several lines so that
    # they do not overlap the neighbouring bar.
    if has_multiple_conditions:
        xtick_labels = [f'{_wrap_model_label(m)}\n({c})'
                        for m, c in zip(model_names, conditions)]
    else:
        xtick_labels = [_wrap_model_label(m) for m in model_names]
    ax.set_xticklabels(xtick_labels, fontsize=9, rotation=0, ha='center')
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    # Leave room for the labels above the highest error bar
    ax.set_ylim(0, min(1.05, y_headroom + label_gap * 3))

    from matplotlib.patches import Patch
    if has_multiple_conditions:
        unique_conditions = list(dict.fromkeys(conditions))
        legend_elements = [
            Patch(facecolor=_condition_color(c), label=c.capitalize())
            for c in unique_conditions
        ]
        # Legend OUTSIDE the plot area: inside the frame (loc='upper right') it would cover
        # the value labels of the bars on the right when they are tall.
        ax.legend(
            handles=legend_elements, loc='lower center',
            bbox_to_anchor=(0.5, 1.01), ncol=len(unique_conditions),
            frameon=False, fontsize=10,
        )
    ax.set_title(f'Model Comparison — {metric.replace("_", " ").title()}',
                 fontsize=14, pad=30 if has_multiple_conditions else 12)

    plt.tight_layout()

    if save:
        filename = f"model_comparison_{metric}.png"
        filepath = os.path.join(_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        logger.info(f"Model comparison chart saved: {filepath}")

    plt.close()


def plot_cv_boxplot(
    results_list: List[Dict],
    metric: str = "f1_weighted",
    save: bool = True
) -> None:
    """
    Plots a boxplot of the distribution of a metric over the folds for every model.
    Accepts both a list of dicts and a list of floats/ints.
    """
    _dir = ensure_output_dir()

    conditions = [r['condition'] for r in results_list]
    has_multiple_conditions = len(set(conditions)) > 1

    model_names = []
    data = []

    for r in results_list:
        model_names.append(r['model_name'])

        # Prefer 'fold_results' (in memory, from the configuration runner),
        # fallback 'fold_metrics' (from the serialized JSON).
        # The two keys hold the same data under different names depending on the caller.
        fold_data = r.get('fold_results', r.get('fold_metrics', []))

        fold_values = []
        if isinstance(fold_data, list) and len(fold_data) > 0:
            # Case A: list of dictionaries
            #   - In memory: output of compute_all_metrics(), may contain
            #     np.ndarray (confusion_matrix) and dict (f1_per_class)
            #   - From JSON: already serialized, only floats and dicts of floats
            if isinstance(fold_data[0], dict):
                fold_values = [
                    float(fm[metric])
                    for fm in fold_data
                    if isinstance(fm, dict) and metric in fm
                ]
            # Case B: list of plain float/int numbers
            elif isinstance(fold_data[0], (int, float)):
                fold_values = [float(fm) for fm in fold_data if isinstance(fm, (int, float))]

        # Fallback in case no data could be extracted
        if not fold_values:
            logger.warning(
                f"Cannot extract metric '{metric}' for {r['model_name']} "
                f"({r['condition']}). Check the key 'fold_results' or 'fold_metrics'."
            )
            fold_values = [0.0]

        data.append(fold_values)
        # NOTE: do NOT append to conditions again — already built above

    _BASE_COLORS = {'baseline': '#4C72B0', 'augmented': '#55A868'}
    _TAB10 = plt.cm.tab10.colors
    _seen: dict = {}
    def _condition_color(c):
        if c in _BASE_COLORS:
            return _BASE_COLORS[c]
        if c not in _seen:
            _seen[c] = _TAB10[len(_seen) % len(_TAB10)]
        return _seen[c]
    colors = [_condition_color(c) for c in conditions]

    fig, ax = plt.subplots(figsize=(max(12, len(model_names) * 1.8), 7))

    bp = ax.boxplot(
        data,
        patch_artist=True,
        notch=False,
        widths=0.5,
        medianprops=dict(color='black', linewidth=2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker='o', markersize=5, linestyle='none', alpha=0.6)
    )

    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_xticks(range(1, len(model_names) + 1))
    # Horizontal labels for readability; long names are broken at _ into several lines so that
    # they do not overlap the neighbouring bar.
    if has_multiple_conditions:
        xtick_labels = [f'{_wrap_model_label(m)}\n({c})'
                        for m, c in zip(model_names, conditions)]
    else:
        xtick_labels = [_wrap_model_label(m) for m in model_names]
    ax.set_xticklabels(xtick_labels, fontsize=9, rotation=0, ha='center')
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
    ax.grid(axis='y', alpha=0.3)

    from matplotlib.patches import Patch
    if has_multiple_conditions:
        unique_conditions = list(dict.fromkeys(conditions))
        legend_elements = [
            Patch(facecolor=_condition_color(c), alpha=0.75, label=c.capitalize())
            for c in unique_conditions
        ]
        # Outside the plot area — inside the frame it would cover the boxes/outliers on the right
        ax.legend(
            handles=legend_elements, loc='lower center',
            bbox_to_anchor=(0.5, 1.01), ncol=len(unique_conditions),
            frameon=False, fontsize=10,
        )
    ax.set_title(
        f'Model Comparison (Boxplot) — {metric.replace("_", " ").title()}',
        fontsize=14, pad=30 if has_multiple_conditions else 12,
    )

    plt.tight_layout()

    if save:
        filename = f"cv_boxplot_{metric}.png"
        filepath = os.path.join(_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        logger.info(f"CV boxplot saved: {filepath}")

    plt.close()


if __name__ == "__main__":
    print("Testing visualization module...")

    # Test case 1: dummy with a dict structure
    dummy_results_dict = [
        {
            'model_name': 'CNN1D', 'condition': 'baseline',
            'mean_metrics': {'f1_weighted_mean': 0.62, 'f1_weighted_std': 0.03},
            'fold_metrics': [{'f1_weighted': v} for v in [0.60, 0.63, 0.65, 0.61, 0.59]],
        }
    ]
    plot_cv_boxplot(dummy_results_dict, metric='f1_weighted', save=False)

    # Test case 2: dummy with a raw float list structure
    dummy_results_float = [
        {
            'model_name': 'LSTM', 'condition': 'baseline',
            'mean_metrics': {'f1_weighted_mean': 0.58, 'f1_weighted_std': 0.04},
            'fold_metrics': [0.55, 0.60, 0.57, 0.62, 0.56],
        }
    ]
    plot_cv_boxplot(dummy_results_float, metric='f1_weighted', save=False)

    print("Visualization module loaded and tested successfully with both formats.")