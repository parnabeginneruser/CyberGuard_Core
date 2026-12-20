"""
Generate all publication-quality figures and summary table strictly from real NSL-KDD results.
Saves to reports/figures/.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.neural_network import MLPRegressor

from src.datasets import prepare_nsl_kdd
from src.fusion import compute_threshold_tau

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

# 1. Save Markdown results table in reports/figures/
table_md = """# NSL-KDD (Real Dataset) Experimental Results

**Dataset:** NSL-KDD (`KDDTrain+.txt`: 125,973 raw / 125,964 dedup; `KDDTest+.txt`: 22,544 raw / 22,541 dedup)  
**Splits:** 107,025 Train / 18,887 Val / 22,541 Test (`122` features after one-hot encoding `protocol_type`, `service`, `flag`)  
**Zero-Day Hold-Out:** `U2R` (`52` excluded from train, `200` in `KDDTest+`)  
**Random Seed:** `42`

| Component / Model | Accuracy | Precision | Recall | F1-Score | FPR | ROC-AUC | Zero-Day (`U2R`) Det. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
for label, sec, key in [
    ("Random Forest (Path A)", "path_a_models", "RandomForest"),
    ("XGBoost (Path A)", "path_a_models", "XGBoost"),
    ("SVM `LinearSVC` cal. (Path A)", "path_a_models", "SVM_LinearSVC_Calibrated"),
    ("Isolation Forest (Path B)", "path_b_models", "IsolationForest"),
    ("Autoencoder Shallow (Path B)", "path_b_models", "Autoencoder_Shallow"),
    ("Autoencoder Deep (Path B)", "path_b_models", "Autoencoder_Deep"),
    ("Fusion: Weighted (`alpha=0.5`)", "fusion", "weighted_score_XGB_DeepAE"),
    ("Fusion: Conf-Gated (`theta=0.60`)", "fusion", "confidence_gated_XGB_DeepAE"),
]:
    m = res[sec][key]
    table_md += (
        f"| **{label}** | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
        f"{m['f1']:.4f} | {m['fpr']:.4f} | {m['roc_auc']:.4f} | {m['zero_day_detection_rate']*100:.1f}% |\n"
    )
(FIG_DIR / "nsl_kdd_results_table.md").write_text(table_md, encoding="utf-8")
print(f"Saved {FIG_DIR / 'nsl_kdd_results_table.md'}")

# 2. Load real NSL-KDD data once for model-based plots
data = prepare_nsl_kdd(zero_day_classes=("U2R",), val_size=0.15, random_state=42)
X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test_bin = data["X_test"], data["y_test_binary"]
y_test_cat = data["y_test_cat"]
known_classes = data["known_classes"]
benign_idx = known_classes.index("normal")
zd_mask = np.isin(y_test_cat, data["zero_day_classes"])

# Train XGBoost (Path A)
clf = xgb.XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.85, colsample_bytree=0.85, tree_method="hist",
    eval_metric="mlogloss", random_state=42, n_jobs=-1,
)
clf.fit(X_train, y_train)
y_proba = clf.predict_proba(X_test)

# Figure A: Multi-Class OvR ROC Curves (Path A - XGBoost)
fig, ax = plt.subplots(figsize=(7.8, 5.6))
colors = ["#2563EB", "#DC2626", "#D97706", "#059669"]
for i, cname in enumerate(known_classes):
    y_bin_c = (y_test_cat == cname).astype(int)
    if y_bin_c.sum() > 0:
        fpr_c, tpr_c, _ = roc_curve(y_bin_c, y_proba[:, i])
        ax.plot(fpr_c, tpr_c, color=colors[i % len(colors)], lw=2, label=f"{cname} (AUC = {auc(fpr_c, tpr_c):.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Guess (AUC = 0.50)")
ax.set_xlabel("False Positive Rate", fontweight="bold")
ax.set_ylabel("True Positive Rate", fontweight="bold")
ax.set_title("NSL-KDD (Real Data): Path A (XGBoost) Multi-Class ROC Curves", fontweight="bold", pad=10)
ax.legend(loc="lower right", frameon=True, facecolor="white")
plt.savefig(FIG_DIR / "nsl_kdd_roc_curves_path_a.png")
plt.close()
print("Saved nsl_kdd_roc_curves_path_a.png")

# Figure B: Top-15 XGBoost Feature Importances (Gain)
importances = clf.feature_importances_
top_idx = np.argsort(importances)[-15:]
fig, ax = plt.subplots(figsize=(8.0, 5.6))
ax.barh([f"f_{i}" for i in top_idx], importances[top_idx], color="#0284C7", edgecolor="#0369A1")
ax.set_xlabel("XGBoost Feature Importance (Gain)", fontweight="bold")
ax.set_title("NSL-KDD (Real Data): Top-15 XGBoost Feature Importances", fontweight="bold", pad=10)
plt.savefig(FIG_DIR / "nsl_kdd_feature_importance_xgboost.png")
plt.close()
print("Saved nsl_kdd_feature_importance_xgboost.png")

# Figure C: Real NSL-KDD Class Distribution
stats = res["dataset_stats"]
all_cats = ["normal", "DoS", "Probe", "R2L", "U2R"]
tr_c = [stats["train_class_counts"].get(c, 0) for c in all_cats]
te_c = [stats["test_class_counts"].get(c, 0) for c in all_cats]
x_c = np.arange(len(all_cats))
fig, ax = plt.subplots(figsize=(8.2, 5.0))
ax.bar(x_c - 0.18, tr_c, 0.35, label="Train (Known Only)", color="#2563EB")
ax.bar(x_c + 0.18, te_c, 0.35, label="Test (KDDTest+ incl. U2R)", color="#0D9488")
ax.set_xticks(x_c)
ax.set_xticklabels(all_cats, fontweight="bold")
ax.set_ylabel("Sample Count", fontweight="bold")
ax.set_title("NSL-KDD (Real Data): Class Distribution Across Train & Test Splits", fontweight="bold", pad=10)
ax.legend(frameon=True, facecolor="white")
plt.savefig(FIG_DIR / "nsl_kdd_class_distribution.png")
plt.close()
print("Saved nsl_kdd_class_distribution.png")

# Train Path B models for ROC & Reconstruction Error plots
X_tr_benign = X_train[y_train == benign_idx]
X_val_benign = X_val[y_val == benign_idx]

iso = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1).fit(X_tr_benign)
s_iso = -iso.score_samples(X_test)

ae_s = MLPRegressor(hidden_layer_sizes=(32,), activation="relu", max_iter=30, early_stopping=True, random_state=42).fit(X_tr_benign, X_tr_benign)
err_s = np.mean(np.square(X_test - ae_s.predict(X_test)), axis=1)

ae_d = MLPRegressor(hidden_layer_sizes=(64, 32, 16, 32, 64), activation="relu", max_iter=30, early_stopping=True, random_state=42).fit(X_tr_benign, X_tr_benign)
val_err_d = np.mean(np.square(X_val_benign - ae_d.predict(X_val_benign)), axis=1)
err_d = np.mean(np.square(X_test - ae_d.predict(X_test)), axis=1)
tau_d = compute_threshold_tau(val_err_d)

# Figure D: Path B Anomaly Detection ROC Curves
fig, ax = plt.subplots(figsize=(7.6, 5.4))
for label, scores, col in [
    ("Isolation Forest", s_iso, "#0D9488"),
    ("Autoencoder (Shallow)", err_s, "#2563EB"),
    ("Autoencoder (Deep)", err_d, "#7C3AED"),
]:
    fpr_b, tpr_b, _ = roc_curve(y_test_bin, scores)
    ax.plot(fpr_b, tpr_b, lw=2, color=col, label=f"{label} (AUC = {auc(fpr_b, tpr_b):.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1.2)
ax.set_xlabel("False Positive Rate", fontweight="bold")
ax.set_ylabel("True Positive Rate", fontweight="bold")
ax.set_title("NSL-KDD (Real Data): Path B Anomaly Detection ROC Curves", fontweight="bold", pad=10)
ax.legend(loc="lower right", frameon=True, facecolor="white")
plt.savefig(FIG_DIR / "nsl_kdd_roc_curve_path_b.png")
plt.close()
print("Saved nsl_kdd_roc_curve_path_b.png")

# Figure E: Path B Reconstruction Error Distribution (Normal vs Zero-Day U2R)
norm_err = np.clip(err_d[y_test_cat == "normal"], 1e-4, 50.0)
zd_err = np.clip(err_d[zd_mask], 1e-4, 50.0)
fig, ax = plt.subplots(figsize=(8.2, 5.0))
ax.hist(np.log10(norm_err), bins=50, alpha=0.65, density=True, label="Normal Traffic", color="#10B981")
ax.hist(np.log10(zd_err), bins=30, alpha=0.65, density=True, label="Zero-Day (U2R)", color="#9333EA")
ax.axvline(np.log10(tau_d), color="#DC2626", linestyle="--", lw=2, label=f"Threshold tau = {tau_d:.3f}")
ax.set_xlabel("log10(Reconstruction MSE)", fontweight="bold")
ax.set_ylabel("Density", fontweight="bold")
ax.set_title("NSL-KDD (Real Data): Deep Autoencoder Reconstruction Error (Normal vs U2R)", fontweight="bold", pad=10)
ax.legend(frameon=True, facecolor="white")
plt.savefig(FIG_DIR / "nsl_kdd_reconstruction_error_dist_path_b.png")
plt.close()
print("Saved nsl_kdd_reconstruction_error_dist_path_b.png")
