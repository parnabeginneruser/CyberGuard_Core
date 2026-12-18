import os
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    classification_report,
    roc_auc_score,
)

# Append project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cyberguard_core import DataPreprocessor, KnownAttackClassifier, ZeroDayAutoencoder, CyberGuardEngine

# Publication quality matplotlib setup
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.sans-serif": "Arial",
    "font.family": "sans-serif",
    "figure.titlesize": 14,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.autolayout": True,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def main():
    reports_dir = PROJECT_ROOT / "reports"
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Output directory for research figures: {figures_dir.resolve()}")

    # ------------------------------------------------------------------------
    # Load Models & Preprocessor
    # ------------------------------------------------------------------------
    print("Loading Preprocessor and Models...")
    pre = DataPreprocessor.load("models/preprocessor.joblib")

    clf = KnownAttackClassifier()
    clf.load("models")

    autoencoder = ZeroDayAutoencoder()
    autoencoder.load("models")

    # ------------------------------------------------------------------------
    # Load Telemetry Datasets
    # ------------------------------------------------------------------------
    print("Loading Telemetry Datasets...")
    df_train = pd.read_csv("data/synthetic/train_known_traffic.csv")
    df_test_known = pd.read_csv("data/synthetic/test_known_traffic.csv")
    df_test_zeroday = pd.read_csv("data/synthetic/test_zero_day_attacks.csv")

    X_test_known, y_test_known = pre.transform(df_test_known, target_col="label")
    X_test_zeroday, _ = pre.transform(df_test_zeroday)

    class_names = clf.class_names
    n_classes = len(class_names)

    # Predictions & Probabilities for Path A
    y_proba_known = clf.model.predict_proba(X_test_known)
    y_pred_known = clf.model.predict(X_test_known)

    # ------------------------------------------------------------------------
    # Figure 1: Confusion Matrix (Path A)
    # ------------------------------------------------------------------------
    print("Generating Figure 1: Confusion Matrix...")
    cm = confusion_matrix(y_test_known, y_pred_known, labels=list(range(n_classes)))
    
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
        linewidths=0.5,
        linecolor="#CBD5E1",
    )
    ax.set_title("Figure 1: Path A (XGBoost) Multi-Class Confusion Matrix", pad=12, fontweight="bold")
    ax.set_xlabel("Predicted Threat Class", fontweight="bold", labelpad=8)
    ax.set_ylabel("True Telemetry Label", fontweight="bold", labelpad=8)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig1_path = figures_dir / "fig1_confusion_matrix.png"
    plt.savefig(fig1_path)
    plt.close()

    # ------------------------------------------------------------------------
    # Figure 2: Multi-Class OvR ROC Curves (Path A)
    # ------------------------------------------------------------------------
    print("Generating Figure 2: Multi-Class ROC Curves...")
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2563EB", "#DC2626", "#D97706", "#059669", "#7C3AED", "#DB2777"]

    for i in range(n_classes):
        y_binary = (y_test_known == i).astype(int)
        if np.sum(y_binary) > 0:
            fpr, tpr, _ = roc_curve(y_binary, y_proba_known[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(
                fpr,
                tpr,
                color=colors[i % len(colors)],
                lw=2,
                label=f"{class_names[i]} (AUC = {roc_auc:.4f})",
            )

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Guess (AUC = 0.50)")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontweight="bold")
    ax.set_title("Figure 2: Path A (XGBoost) Multi-Class ROC Curves (One-vs-Rest)", pad=12, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)
    fig2_path = figures_dir / "fig2_roc_curves_path_a.png"
    plt.savefig(fig2_path)
    plt.close()

    # ------------------------------------------------------------------------
    # Figure 3: Precision-Recall Curves (Path A)
    # ------------------------------------------------------------------------
    print("Generating Figure 3: Precision-Recall Curves...")
    fig, ax = plt.subplots(figsize=(8, 6))

    for i in range(n_classes):
        y_binary = (y_test_known == i).astype(int)
        if np.sum(y_binary) > 0:
            prec, rec, _ = precision_recall_curve(y_binary, y_proba_known[:, i])
            ap_score = average_precision_score(y_binary, y_proba_known[:, i])
            ax.plot(
                rec,
                prec,
                color=colors[i % len(colors)],
                lw=2,
                label=f"{class_names[i]} (AP = {ap_score:.4f})",
            )

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("Recall (Sensitivity)", fontweight="bold")
    ax.set_ylabel("Precision (Positive Predictive Value)", fontweight="bold")
    ax.set_title("Figure 3: Path A Precision-Recall Curves under Class Imbalance", pad=12, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9)
    fig3_path = figures_dir / "fig3_precision_recall_curves_path_a.png"
    plt.savefig(fig3_path)
    plt.close()

    # ------------------------------------------------------------------------
    # Figure 4: Per-Class Precision / Recall / F1 Bar Chart (Path A)
    # ------------------------------------------------------------------------
    print("Generating Figure 4: Per-Class Performance Metrics...")
    rep = classification_report(
        y_test_known,
        y_pred_known,
        labels=list(range(n_classes)),
        target_names=class_names,
        output_dict=True,
    )
    
    metrics_df = pd.DataFrame([
        {"Class": c, "Precision": rep[c]["precision"], "Recall": rep[c]["recall"], "F1-Score": rep[c]["f1-score"]}
        for c in class_names
    ])

    x = np.arange(len(class_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5.5))
    rects1 = ax.bar(x - width, metrics_df["Precision"], width, label="Precision", color="#3B82F6")
    rects2 = ax.bar(x, metrics_df["Recall"], width, label="Recall", color="#10B981")
    rects3 = ax.bar(x + width, metrics_df["F1-Score"], width, label="F1-Score", color="#8B5CF6")

    ax.set_ylabel("Score (0.0 to 1.0)", fontweight="bold")
    ax.set_title("Figure 4: Path A Per-Class Evaluation Metrics", pad=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=25, ha="right")
    ax.set_ylim([0.0, 1.15])
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    # Add bar values
    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig4_path = figures_dir / "fig4_per_class_metrics_path_a.png"
    plt.savefig(fig4_path)
    plt.close()

    # ------------------------------------------------------------------------
    # Figure 5: Top-15 Feature Importance (Path A)
    # ------------------------------------------------------------------------
    print("Generating Figure 5: Feature Importance...")
    feature_importances = clf.get_feature_importances(pre.feature_columns)[:15]
    fi_df = pd.DataFrame(feature_importances).sort_values(by="importance", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(fi_df["feature"], fi_df["importance"], color="#0284C7", edgecolor="#0369A1")
    ax.set_xlabel("XGBoost Feature Importance Weight (Gini Reduction)", fontweight="bold")
    ax.set_title("Figure 5: Top-15 Most Discriminating Network Features (Path A)", pad=12, fontweight="bold")
    
    for bar in bars:
        width = bar.get_width()
        ax.annotate(
            f"{width:.4f}",
            xy=(width, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8.5,
        )

    ax.set_xlim([0, max(max(fi_df["importance"]) * 1.15, 0.01)])
    fig5_path = figures_dir / "fig5_feature_importance_path_a.png"
    plt.savefig(fig5_path)
    plt.close()

    # ------------------------------------------------------------------------
    # Figure 6: Reconstruction Error Distribution (Path B)
    # ------------------------------------------------------------------------
    print("Generating Figure 6: Reconstruction Error Distribution...")
    benign_idx = class_names.index("BENIGN") if "BENIGN" in class_names else 0
    benign_mask = (y_test_known == benign_idx)
    X_test_benign = X_test_known[benign_mask]

    err_benign = autoencoder.compute_reconstruction_errors(X_test_benign)
    err_zeroday = autoencoder.compute_reconstruction_errors(X_test_zeroday)

    threshold_val = float(autoencoder.threshold)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    sns.kdeplot(err_benign, label="Benign Baseline Traffic", color="#10B981", fill=True, alpha=0.35, lw=2, log_scale=True, ax=ax)
    sns.kdeplot(err_zeroday, label="Zero-Day Evasive Threats", color="#9333EA", fill=True, alpha=0.35, lw=2, log_scale=True, ax=ax)
    
    ax.axvline(
        x=threshold_val,
        color="#DC2626",
        linestyle="--",
        linewidth=2.0,
        label=f"Anomaly Threshold T = {threshold_val:.4f}",
    )

    ax.set_xlabel("Autoencoder Reconstruction MSE (Log Scale)", fontweight="bold")
    ax.set_ylabel("Probability Density", fontweight="bold")
    ax.set_title("Figure 6: Path B Deep Autoencoder Reconstruction Loss Distribution", pad=12, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor="white")
    
    fig6_path = figures_dir / "fig6_reconstruction_error_dist_path_b.png"
    plt.savefig(fig6_path)
    plt.close()

    # ------------------------------------------------------------------------
    # Figure 7: ROC Curve for Anomaly Detection (Path B)
    # ------------------------------------------------------------------------
    print("Generating Figure 7: Path B Zero-Day Anomaly ROC Curve...")
    y_ae_true = np.concatenate([np.zeros(len(err_benign)), np.ones(len(err_zeroday))])
    y_ae_scores = np.concatenate([err_benign, err_zeroday])

    fpr_ae, tpr_ae, _ = roc_curve(y_ae_true, y_ae_scores)
    auc_ae = roc_auc_score(y_ae_true, y_ae_scores)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr_ae, tpr_ae, color="#9333EA", lw=2.5, label=f"Path B Autoencoder (AUC = {auc_ae:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Guess (AUC = 0.50)")
    
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False Positive Rate (Benign Flagged as Anomaly)", fontweight="bold")
    ax.set_ylabel("True Positive Rate (Zero-Day Anomaly Detection Rate)", fontweight="bold")
    ax.set_title("Figure 7: Path B Zero-Day Anomaly Detection ROC Curve", pad=12, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white")

    fig7_path = figures_dir / "fig7_roc_curve_path_b.png"
    plt.savefig(fig7_path)
    plt.close()

    # ------------------------------------------------------------------------
    # Figure 8: Class Distribution Across Datasets
    # ------------------------------------------------------------------------
    print("Generating Figure 8: Dataset Class Distribution...")
    train_counts = df_train["label"].value_counts().to_dict()
    test_known_counts = df_test_known["label"].value_counts().to_dict()
    test_zd_counts = df_test_zeroday["label"].value_counts().to_dict()

    all_labels = sorted(list(set(list(train_counts.keys()) + list(test_known_counts.keys()) + list(test_zd_counts.keys()))))
    
    dist_df = pd.DataFrame([
        {
            "Label": lbl,
            "Train Set": train_counts.get(lbl, 0),
            "Test Set (Known)": test_known_counts.get(lbl, 0),
            "Test Set (Zero-Day)": test_zd_counts.get(lbl, 0),
        }
        for lbl in all_labels
    ])

    x = np.arange(len(all_labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - width, dist_df["Train Set"], width, label="Train Known Traffic", color="#2563EB")
    ax.bar(x, dist_df["Test Set (Known)"], width, label="Test Known Traffic", color="#38BDF8")
    ax.bar(x + width, dist_df["Test Set (Zero-Day)"], width, label="Test Zero-Day Traffic", color="#A855F7")

    ax.set_ylabel("Sample Count", fontweight="bold")
    ax.set_title("Figure 8: Class Distribution Across Train, Test, and Zero-Day Evaluation Sets", pad=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(all_labels, rotation=30, ha="right")
    ax.legend(loc="upper right", frameon=True, facecolor="white")
    ax.set_yscale("log")

    fig8_path = figures_dir / "fig8_dataset_class_distribution.png"
    plt.savefig(fig8_path)
    plt.close()

    # ------------------------------------------------------------------------
    # Figure 9: SHAP-style Feature Attribution (Sample Malicious Flow)
    # ------------------------------------------------------------------------
    print("Generating Figure 9: SHAP Feature Attribution (Sample Flow)...")
    from src.cyberguard_xai import CyberGuardXAI
    
    engine = CyberGuardEngine("models")
    engine.load()
    xai = CyberGuardXAI(engine, background_df=df_train.head(100))
    sample_attack_flow = df_test_known[df_test_known["label"] == "DoS_SYN_Flood"]
    if sample_attack_flow.empty:
        sample_attack_flow = df_test_known.head(1)
    else:
        sample_attack_flow = sample_attack_flow.head(1)
    
    explanation = xai.explain_flow_shap(sample_attack_flow)
    top_feats = explanation.top_features[:10]

    feat_names = [f.feature for f in top_feats]
    feat_values = [f.feature_value for f in top_feats]
    attributions = [f.attribution for f in top_feats]
    impacts = [f.impact for f in top_feats]

    # Reverse order for horizontal plot
    feat_labels = [f"{fn} ({fv})" for fn, fv in zip(feat_names, feat_values)][::-1]
    attributions_rev = attributions[::-1]
    impacts_rev = impacts[::-1]

    colors = ["#EF4444" if imp == "PUSHES_ATTACK" else "#10B981" for imp in impacts_rev]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(feat_labels, attributions_rev, color=colors, height=0.6, edgecolor="#1E293B")

    ax.axvline(0, color="#64748B", linestyle="--", linewidth=1.0)
    ax.set_xlabel("SHAP Local Attribution Value (φ)", fontweight="bold")
    ax.set_title(f"Figure 9: SHAP Feature Attribution for Sample {explanation.target_class} Threat Flow", pad=12, fontweight="bold")
    
    for bar, val in zip(bars, attributions_rev):
        width = bar.get_width()
        offset = 0.005 if width >= 0 else -0.015
        ha = "left" if width >= 0 else "right"
        ax.annotate(
            f"{val:+.4f}",
            xy=(width + offset, bar.get_y() + bar.get_height() / 2),
            ha=ha,
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )

    # Custom legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#EF4444", label="Pushes Toward Threat Verdict (Attack Driver)"),
        Patch(facecolor="#10B981", label="Pushes Toward Benign Baseline"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", frameon=True, facecolor="white")

    min_attr = min(attributions) if len(attributions) > 0 else 0
    max_attr = max(attributions) if len(attributions) > 0 else 0
    xmin = min(0.0, min_attr * 1.25 if min_attr < 0 else -0.05)
    xmax = max(0.05, max_attr * 1.25 if max_attr > 0 else 0.05)
    ax.set_xlim([xmin, xmax])

    fig9_path = figures_dir / "fig9_shap_feature_attribution.png"
    plt.savefig(fig9_path)
    plt.close()

    # ------------------------------------------------------------------------
    # Figure 10: Path B Autoencoder Latent Space Manifold & Per-Feature Reconstruction Error
    # ------------------------------------------------------------------------
    print("Generating Figure 10: Path B Autoencoder Latent Manifold & Feature Loss Decomposition...")
    from sklearn.decomposition import PCA

    # Extract Latent Bottleneck Representations (Encoder Output)
    encoder_output = autoencoder.model.get_layer("latent_bottleneck").output
    full_encoder = keras.Model(inputs=autoencoder.model.inputs, outputs=encoder_output)
    
    latent_benign = full_encoder.predict(X_test_benign, verbose=0)
    latent_zeroday = full_encoder.predict(X_test_zeroday, verbose=0)

    # Perform PCA reduction to 2D
    pca = PCA(n_components=2, random_state=42)
    latent_all = np.vstack([latent_benign, latent_zeroday])
    latent_2d = pca.fit_transform(latent_all)

    n_b = len(latent_benign)
    z_benign_2d = latent_2d[:n_b]
    z_zeroday_2d = latent_2d[n_b:]

    # Per-feature reconstruction error calculation
    recon_benign = autoencoder.model.predict(X_test_benign, verbose=0)
    recon_zeroday = autoencoder.model.predict(X_test_zeroday, verbose=0)

    feat_mse_benign = np.mean(np.square(X_test_benign - recon_benign), axis=0)
    feat_mse_zeroday = np.mean(np.square(X_test_zeroday - recon_zeroday), axis=0)

    # Top-10 features with largest error divergence
    feature_names = pre.feature_columns
    diff_mse = feat_mse_zeroday - feat_mse_benign
    top_feat_idx = np.argsort(diff_mse)[::-1][:10]

    top_feat_names = [feature_names[i] for i in top_feat_idx]
    top_mse_b = feat_mse_benign[top_feat_idx]
    top_mse_zd = feat_mse_zeroday[top_feat_idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Subplot 1: Latent Manifold Scatter
    ax1.scatter(z_benign_2d[:, 0], z_benign_2d[:, 1], c="#10B981", alpha=0.45, label="Benign Latent Manifold", s=20)
    ax1.scatter(z_zeroday_2d[:, 0], z_zeroday_2d[:, 1], c="#9333EA", alpha=0.7, label="Zero-Day Anomaly Outliers", s=35, marker="^")
    ax1.set_xlabel(f"Latent PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)", fontweight="bold")
    ax1.set_ylabel(f"Latent PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)", fontweight="bold")
    ax1.set_title("(A) Autoencoder Bottleneck Latent Projection (2D PCA)", pad=10, fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, facecolor="white")

    # Subplot 2: Per-Feature Reconstruction Error Breakdown
    x_bar = np.arange(len(top_feat_names))
    w = 0.35
    ax2.bar(x_bar - w/2, top_mse_b, w, label="Benign Baseline MSE", color="#10B981")
    ax2.bar(x_bar + w/2, top_mse_zd, w, label="Zero-Day Reconstruction MSE", color="#9333EA")
    ax2.set_xticks(x_bar)
    ax2.set_xticklabels(top_feat_names, rotation=35, ha="right", fontsize=9)
    ax2.set_ylabel("Mean Squared Reconstruction Error (MSE)", fontweight="bold")
    ax2.set_title("(B) Feature-Level Reconstruction Distortion Breakdown", pad=10, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, facecolor="white")
    ax2.set_yscale("log")

    fig.suptitle("Figure 10: Path B Deep Autoencoder Latent Manifold & Feature Reconstruction Breakdown", fontsize=14, fontweight="bold", y=1.02)
    
    fig10_path = figures_dir / "fig10_autoencoder_latent_manifold.png"
    plt.savefig(fig10_path)
    plt.close()

    # ------------------------------------------------------------------------
    # Figure 11: Unified Performance Summary (Accuracy, Precision, Recall, F1)
    # ------------------------------------------------------------------------
    print("Generating Figure 11: Unified Performance Summary (Accuracy, Precision, Recall, F1)...")
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    overall_acc = accuracy_score(y_test_known, y_pred_known)
    macro_prec = precision_score(y_test_known, y_pred_known, average="macro")
    macro_rec = recall_score(y_test_known, y_pred_known, average="macro")
    macro_f1 = f1_score(y_test_known, y_pred_known, average="macro")
    weighted_f1 = f1_score(y_test_known, y_pred_known, average="weighted")

    # Per-class metrics
    class_prec = precision_score(y_test_known, y_pred_known, average=None)
    class_rec = recall_score(y_test_known, y_pred_known, average=None)
    class_f1 = f1_score(y_test_known, y_pred_known, average=None)
    cm_full = confusion_matrix(y_test_known, y_pred_known, labels=list(range(n_classes)))
    class_acc = cm_full.diagonal() / np.maximum(cm_full.sum(axis=1), 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={'width_ratios': [1, 1.8]})

    # Subplot 1: Overall System Performance (Accuracy, Precision, Recall, F1)
    summary_metrics = ["Overall Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score", "Weighted F1-Score"]
    summary_values = [overall_acc, macro_prec, macro_rec, macro_f1, weighted_f1]
    colors_summary = ["#2563EB", "#3B82F6", "#10B981", "#8B5CF6", "#6366F1"]

    bars1 = ax1.bar(summary_metrics, summary_values, color=colors_summary, width=0.55, edgecolor="#1E293B")
    ax1.set_ylabel("Metric Score (0.0 to 1.0)", fontweight="bold")
    ax1.set_title("(A) Overall Model Metrics Summary", pad=10, fontweight="bold")
    ax1.set_ylim([0.0, 1.15])
    ax1.set_xticks(range(len(summary_metrics)))
    ax1.set_xticklabels(summary_metrics, rotation=25, ha="right", fontsize=9.5)

    for bar in bars1:
        h = bar.get_height()
        ax1.annotate(
            f"{h:.4f}\n({h*100:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Subplot 2: Per-Class Metric Breakdown (Accuracy, Precision, Recall, F1)
    x = np.arange(len(class_names))
    width = 0.20

    rects_acc = ax2.bar(x - 1.5*width, class_acc, width, label="Accuracy", color="#2563EB")
    rects_prec = ax2.bar(x - 0.5*width, class_prec, width, label="Precision", color="#3B82F6")
    rects_rec = ax2.bar(x + 0.5*width, class_rec, width, label="Recall", color="#10B981")
    rects_f1 = ax2.bar(x + 1.5*width, class_f1, width, label="F1-Score", color="#8B5CF6")

    ax2.set_ylabel("Metric Score (0.0 to 1.0)", fontweight="bold")
    ax2.set_title("(B) Per-Class Performance Breakdown (Accuracy, Precision, Recall, F1)", pad=10, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(class_names, rotation=25, ha="right", fontsize=9.5)
    ax2.set_ylim([0.0, 1.18])
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=9)

    for rects in [rects_acc, rects_prec, rects_rec, rects_f1]:
        for rect in rects:
            h = rect.get_height()
            ax2.annotate(
                f"{h:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.suptitle("Figure 11: CyberGuard Overall Performance Summary (Accuracy, Precision, Recall, F1-Score)", fontsize=13, fontweight="bold", y=1.02)

    fig11_path = figures_dir / "fig11_overall_accuracy_precision_recall_f1.png"
    plt.savefig(fig11_path)
    plt.close()

    print("\n[SUCCESS] All publication figures generated successfully in reports/figures/!")


if __name__ == "__main__":
    main()


