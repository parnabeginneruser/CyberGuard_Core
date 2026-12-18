"""
========================================================================================
RESEARCH FIGURE GENERATION SCRIPT (REPRODUCIBLE & STANDALONE)
CyberGuard AI: Path A XGBoost Known-Attack Detector Evaluation
Publication Target: Springer Computer Science / Cybersecurity Proceedings
========================================================================================
Requirements:
- Figure 11: Single standalone figure for Overall Model Metrics (Accuracy, Macro Precision, Macro Recall, Macro F1).
  No embedded caption/title inside image.
- Confusion Matrix: Standalone figure for Confusion Matrix with per-class and summary metrics.
- Publication-quality typography, white background, 300+ DPI.
========================================================================================
"""

import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure publication directory
OUTPUT_DIR = Path("research_publication_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Publication grade styling setup
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.family": "sans-serif",
    "figure.titlesize": 13,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Load verified experimental results
with open(OUTPUT_DIR / "evaluation_results.json", "r") as f:
    eval_data = json.load(f)

overall_metrics = eval_data["overall_metrics"]
per_class_metrics = eval_data["per_class_metrics"]
class_names = eval_data["class_names"]
cm = np.array(eval_data["confusion_matrix"])
total_samples = eval_data["total_samples"]


def plot_fig11_overall_classification_performance():
    """
    Figure 11: Overall Classification Performance of the Path A (XGBoost) Known-Attack Detector
    STANDALONE FIGURE:
    - Pure chart, NO embedded figure caption or paper title inside the image.
    - One overall Accuracy value, Macro Precision, Macro Recall, Macro F1-score, and Weighted F1.
    - Actual calculated experimental values with numeric annotations above bars.
    - Subtle horizontal gridlines, professional colors, non-truncated axis [0.0, 1.15].
    """
    fig, ax = plt.subplots(figsize=(8.5, 5.0))

    metric_names = [
        "Overall Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1-Score",
        "Weighted F1-Score"
    ]
    metric_values = [
        overall_metrics["overall_accuracy"],
        overall_metrics["macro_precision"],
        overall_metrics["macro_recall"],
        overall_metrics["macro_f1_score"],
        overall_metrics["weighted_f1_score"]
    ]

    # Academic palette: Deep Navy, Cobalt Blue, Teal, Indigo, Slate Violet
    colors = ["#1E3A8A", "#2563EB", "#0D9488", "#4F46E5", "#7C3AED"]

    bars = ax.bar(
        metric_names,
        metric_values,
        color=colors,
        width=0.52,
        edgecolor="#0F172A",
        linewidth=1.2
    )

    ax.set_ylabel("Metric Score (0.0 to 1.0)", fontweight="bold", labelpad=8)
    ax.set_ylim([0.0, 1.15])
    ax.set_xticks(range(len(metric_names)))
    ax.set_xticklabels(metric_names, rotation=15, ha="right", fontsize=10, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.7, color="#CBD5E1")
    ax.set_axisbelow(True)

    # Annotate numeric values above each bar
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{h:.4f}\n({h*100:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A"
        )

    out_path = OUTPUT_DIR / "fig11_overall_classification_performance.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Generated: {out_path.resolve()}")


def plot_confusion_matrix_with_metrics():
    """
    Standalone Confusion Matrix figure:
    - 6x6 Multi-Class Confusion Matrix Heatmap.
    - Integrated formal table of Accuracy, Precision, Recall, F1-Score, and Support.
    - Clean scientific styling suitable for Springer publications.
    """
    fig, (ax_cm, ax_tbl) = plt.subplots(
        1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.15, 1.05]}
    )

    # 1. Heatmap
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax_cm,
        linewidths=0.8,
        linecolor="#CBD5E1",
        annot_kws={"size": 10.5, "weight": "bold"}
    )
    ax_cm.set_title("Path A Multi-Class Confusion Matrix", pad=12, fontweight="bold", fontsize=12)
    ax_cm.set_xlabel("Predicted Threat Class", fontweight="bold", labelpad=8)
    ax_cm.set_ylabel("True Telemetry Label", fontweight="bold", labelpad=8)
    ax_cm.tick_params(axis="x", rotation=28)
    ax_cm.tick_params(axis="y", rotation=0)

    # 2. Metrics Table
    table_data = []
    for c in class_names:
        m = per_class_metrics[c]
        table_data.append([
            c,
            f"{m['ovr_accuracy']:.4f}",
            f"{m['precision']:.4f}",
            f"{m['recall']:.4f}",
            f"{m['f1_score']:.4f}",
            str(m["support"])
        ])

    table_data.append([
        "Macro Avg",
        "-",
        f"{overall_metrics['macro_precision']:.4f}",
        f"{overall_metrics['macro_recall']:.4f}",
        f"{overall_metrics['macro_f1_score']:.4f}",
        str(total_samples)
    ])
    table_data.append([
        "Overall Model",
        f"Acc: {overall_metrics['overall_accuracy']:.4f}",
        "-",
        "-",
        f"Weighted F1: {overall_metrics['weighted_f1_score']:.4f}",
        str(total_samples)
    ])

    col_labels = ["Class", "Accuracy (OvR)", "Precision", "Recall", "F1-Score", "Support"]

    ax_tbl.axis("off")
    table = ax_tbl.table(
        cellText=table_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        colColours=["#E2E8F0"] * len(col_labels)
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.15, 1.8)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold", color="#0F172A")
            cell.set_facecolor("#CBD5E1")
        elif row >= len(class_names) + 1:
            cell.set_text_props(weight="bold", color="#1E3A8A")
            cell.set_facecolor("#EFF6FF")
        else:
            if col == 0:
                cell.set_text_props(weight="bold", color="#1E293B")
            cell.set_facecolor("#F8FAFC" if row % 2 == 0 else "#FFFFFF")

    ax_tbl.set_title("Classification Metrics (Accuracy, Precision, Recall, F1)", pad=12, fontweight="bold", fontsize=12)

    out_path = OUTPUT_DIR / "confusion_matrix.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Generated: {out_path.resolve()}")


if __name__ == "__main__":
    print("Generating Figure 11 (Overall Model Metrics)...")
    plot_fig11_overall_classification_performance()
    print("Generating Confusion Matrix with Metrics Table...")
    plot_confusion_matrix_with_metrics()
    print("All research publication figures generated successfully in research_publication_outputs/.")

