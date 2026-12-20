"""
Generate publication-quality figures strictly from real NSL-KDD results.
Saves to reports/figures/.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.metrics import confusion_matrix

from src.datasets import prepare_nsl_kdd

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.family": "sans-serif",
    "figure.titlesize": 13,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.5,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

RESULTS_PATH = Path("results/nsl_kdd.json")
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

with open(RESULTS_PATH, "r", encoding="utf-8") as f:
    res = json.load(f)

# Collect all 8 rows in order
rows = []
label_map = {
    "RandomForest": "RF (Path A)",
    "XGBoost": "XGBoost (Path A)",
    "SVM_LinearSVC_Calibrated": "SVM (Path A)",
    "IsolationForest": "IsoForest (Path B)",
    "Autoencoder_Shallow": "AE Shallow (Path B)",
    "Autoencoder_Deep": "AE Deep (Path B)",
    "weighted_score_XGB_DeepAE": "Fusion: Weighted",
    "confidence_gated_XGB_DeepAE": "Fusion: Conf-Gated",
}
for k in ("RandomForest", "XGBoost", "SVM_LinearSVC_Calibrated"):
    rows.append((label_map[k], res["path_a_models"][k]))
for k in ("IsolationForest", "Autoencoder_Shallow", "Autoencoder_Deep"):
    rows.append((label_map[k], res["path_b_models"][k]))
for k in ("weighted_score_XGB_DeepAE", "confidence_gated_XGB_DeepAE"):
    rows.append((label_map[k], res["fusion"][k]))

names = [r[0] for r in rows]
acc = [r[1]["accuracy"] for r in rows]
prec = [r[1]["precision"] for r in rows]
rec = [r[1]["recall"] for r in rows]
f1 = [r[1]["f1"] for r in rows]
auc = [r[1]["roc_auc"] for r in rows]
fpr = [r[1]["fpr"] for r in rows]
zd = [r[1]["zero_day_detection_rate"] for r in rows]

# ------------------------------------------------------------------
# Figure 1: Full Model & Fusion Comparison (Acc, Prec, Rec, F1, AUC)
# ------------------------------------------------------------------
x = np.arange(len(names))
w = 0.16
fig, ax = plt.subplots(figsize=(13.5, 5.8))
bars_list = [
    ax.bar(x - 2 * w, acc,  w, label="Accuracy",  color="#1E3A8A"),
    ax.bar(x - 1 * w, prec, w, label="Precision", color="#2563EB"),
    ax.bar(x + 0 * w, rec,  w, label="Recall",    color="#0D9488"),
    ax.bar(x + 1 * w, f1,   w, label="F1-Score",  color="#7C3AED"),
    ax.bar(x + 2 * w, auc,  w, label="ROC-AUC",   color="#D97706"),
]
ax.set_ylim(0.0, 1.18)
ax.set_ylabel("Score (0.0 – 1.0)", fontweight="bold")
ax.set_title("NSL-KDD (Real Data): Path A, Path B, and Hybrid Fusion Comparison", fontweight="bold", pad=12)
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=22, ha="right", fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=5, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

for rects in bars_list:
    for rect in rects:
        h = rect.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=6.5,
            rotation=90,
        )

out_comp = FIG_DIR / "nsl_kdd_model_comparison.png"
plt.savefig(out_comp)
plt.close()
print(f"Saved {out_comp}")

# ------------------------------------------------------------------
# Figure 2: Zero-Day (U2R) Detection Rate vs False Positive Rate
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))
colors_zd = ["#2563EB"] * 3 + ["#0D9488"] * 3 + ["#7C3AED"] * 2

b1 = ax1.bar(x, [v * 100 for v in zd], color=colors_zd, edgecolor="#0F172A", linewidth=0.8)
ax1.set_title("Zero-Day (U2R) Detection Rate (%)", fontweight="bold", pad=10)
ax1.set_ylabel("Detection Rate (%)", fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(names, rotation=28, ha="right")
ax1.set_ylim(0, max(v * 100 for v in zd) * 1.3 + 1)
ax1.grid(axis="y", linestyle="--", alpha=0.6)
for rect in b1:
    h = rect.get_height()
    ax1.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

b2 = ax2.bar(x, [v * 100 for v in fpr], color=colors_zd, edgecolor="#0F172A", linewidth=0.8)
ax2.set_title("False Positive Rate (FPR) on Normal Traffic (%)", fontweight="bold", pad=10)
ax2.set_ylabel("FPR (%) — lower is better", fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels(names, rotation=28, ha="right")
ax2.set_ylim(0, max(v * 100 for v in fpr) * 1.3 + 0.5)
ax2.grid(axis="y", linestyle="--", alpha=0.6)
for rect in b2:
    h = rect.get_height()
    ax2.annotate(f"{h:.2f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

fig.suptitle("NSL-KDD (Real Data): Zero-Day (U2R) Discovery vs False Alarm Trade-off", fontweight="bold", y=1.02)
out_zd = FIG_DIR / "nsl_kdd_zeroday_fpr.png"
plt.savefig(out_zd)
plt.close()
print(f"Saved {out_zd}")

# ------------------------------------------------------------------
# Figure 3: Real NSL-KDD Binary Confusion Matrix (XGBoost Path A)
# ------------------------------------------------------------------
data = prepare_nsl_kdd(zero_day_classes=("U2R",), val_size=0.15, random_state=42)
clf = xgb.XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.85, colsample_bytree=0.85, tree_method="hist",
    eval_metric="mlogloss", random_state=42, n_jobs=-1,
)
clf.fit(data["X_train"], data["y_train"])
benign_idx = data["known_classes"].index("normal")
y_pred_bin = (clf.predict(data["X_test"]) != benign_idx).astype(int)
y_true_bin = data["y_test_binary"]
cm = confusion_matrix(y_true_bin, y_pred_bin)

xm = res["path_a_models"]["XGBoost"]
fig, ax = plt.subplots(figsize=(6.8, 5.6))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Normal", "Attack"], yticklabels=["Normal", "Attack"],
    cbar=True, ax=ax, linewidths=1.0, linecolor="#CBD5E1",
    annot_kws={"size": 13, "weight": "bold"},
)
ax.set_xlabel("Predicted Label", fontweight="bold", labelpad=8)
ax.set_ylabel("True Label", fontweight="bold", labelpad=8)
ax.set_title(
    f"NSL-KDD Real Test Set — XGBoost (Path A)\n"
    f"Acc={xm['accuracy']:.4f} | Prec={xm['precision']:.4f} | Rec={xm['recall']:.4f} | F1={xm['f1']:.4f} | AUC={xm['roc_auc']:.4f}",
    fontweight="bold", pad=12, fontsize=10.5,
)
out_cm = FIG_DIR / "nsl_kdd_confusion_matrix_xgboost.png"
plt.savefig(out_cm)
plt.close()
print(f"Saved {out_cm}")
