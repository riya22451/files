"""
visualize.py
------------
All plots referenced in the paper:
  - Accuracy / F1 comparison bar chart (Figure equivalent of Table 1 & 2)
  - Confusion matrices
  - Training loss curves
  - PCA variance plot
  - Radar chart for multi-metric comparison
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.decomposition import PCA

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

COLORS = {
    "Classical SVM":      "#4C72B0",
    "Classical Random Forest": "#DD8452",
    "Classical MLP":      "#55A868",
    "Quantum SVM":        "#C44E52",
    "VQC":                "#8172B2",
    "Hybrid QNN":         "#937860",
}
DEFAULT_COLOR = "#64B5CD"


def _save(fig, name: str):
    path = os.path.join(RESULTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {path}")
    return path


# ── 1. Accuracy & F1 bar chart ────────────────────────────────────────────────

def plot_comparison(results: dict, title: str = "IDS Model Comparison"):
    """
    results: { model_name: {"accuracy": ..., "f1": ..., ...} }
    """
    models = list(results.keys())
    accs   = [results[m]["accuracy"] for m in models]
    f1s    = [results[m]["f1"]       for m in models]

    x   = np.arange(len(models))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.5), 5))

    bars1 = ax.bar(x - w/2, accs, w, label="Accuracy",
                   color=[COLORS.get(m, DEFAULT_COLOR) for m in models], alpha=0.85)
    bars2 = ax.bar(x + w/2, f1s,  w, label="F1 Score",
                   color=[COLORS.get(m, DEFAULT_COLOR) for m in models], alpha=0.55,
                   hatch="//")

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title, fontweight="bold")
    ax.legend()
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    return _save(fig, "model_comparison.png")


# ── 2. Confusion Matrices ─────────────────────────────────────────────────────

def plot_confusion_matrices(results: dict):
    """Plot one confusion matrix per model in a grid."""
    models = list(results.keys())
    n      = len(models)
    cols   = min(3, n)
    rows   = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    axes = np.array(axes).reshape(-1) if n > 1 else [axes]

    for ax, m in zip(axes, models):
        cm = results[m].get("confusion_matrix")
        if cm is None:
            ax.axis("off")
            continue
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(m, fontsize=9, fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normal", "Attack"])
        ax.set_yticklabels(["Normal", "Attack"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black",
                        fontsize=12, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046)

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle("Confusion Matrices – All Models", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "confusion_matrices.png")


# ── 3. Training Loss Curves ───────────────────────────────────────────────────

def plot_loss_curves(loss_dict: dict):
    """
    loss_dict: { model_name: [loss_epoch_1, loss_epoch_2, ...] }
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, losses in loss_dict.items():
        color = COLORS.get(name, DEFAULT_COLOR)
        ax.plot(range(1, len(losses)+1), losses, label=name, color=color, linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (MSE / BCE)")
    ax.set_title("Training Loss Curves", fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    return _save(fig, "loss_curves.png")


# ── 4. PCA Explained Variance ─────────────────────────────────────────────────

def plot_pca_variance(pca: PCA, n_total_features: int):
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Bar – per-component variance
    axes[0].bar(range(1, len(cumvar)+1), pca.explained_variance_ratio_,
                color="#4C72B0", alpha=0.8)
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Explained Variance Ratio")
    axes[0].set_title("Per-Component Variance")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Line – cumulative variance
    axes[1].plot(range(1, len(cumvar)+1), cumvar, "o-", color="#C44E52", linewidth=2)
    axes[1].axhline(0.95, color="gray", linestyle="--", label="95% threshold")
    axes[1].set_xlabel("Number of Components")
    axes[1].set_ylabel("Cumulative Explained Variance")
    axes[1].set_title(f"PCA: {len(pca.components_)} of {n_total_features} features selected")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("PCA Feature Reduction (Quantum Qubit Budget)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "pca_variance.png")


# ── 5. Radar / Spider Chart ───────────────────────────────────────────────────

def plot_radar(results: dict):
    """Multi-metric radar chart comparing all models."""
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels  = [m.capitalize() for m in metrics]
    N       = len(labels)

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    colors = list(COLORS.values()) + [DEFAULT_COLOR] * 10

    for (model, res), color in zip(results.items(), colors):
        vals = [res.get(m, 0) for m in metrics]
        vals += vals[:1]
        ax.plot(angles, vals, "o-", linewidth=2, label=model, color=color)
        ax.fill(angles, vals, alpha=0.08, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=7)
    ax.set_title("Multi-Metric Model Comparison", fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=8)

    fig.tight_layout()
    return _save(fig, "radar_comparison.png")


# ── 6. Accuracy trend (paper Table 4) ────────────────────────────────────────

def plot_accuracy_trend():
    """Recreate Table 4 from the paper: QML-IDS average accuracy 2022-2025."""
    years = [2022, 2023, 2024, 2025]
    accs  = [95.1, 96.0, 96.8, 97.3]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(years, accs, "o-", color="#C44E52", linewidth=2.5, markersize=8)
    for y, a in zip(years, accs):
        ax.annotate(f"{a}%", (y, a), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=10)
    ax.set_xticks(years)
    ax.set_ylim(93, 99)
    ax.set_xlabel("Year")
    ax.set_ylabel("Average Detection Accuracy (%)")
    ax.set_title("QML-IDS Accuracy Trend (2022–2025)\nSource: Paper Table 4",
                 fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    return _save(fig, "accuracy_trend.png")
