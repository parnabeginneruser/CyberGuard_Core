# CyberGuard: Research Paper Experimental Figures Summary

All 8 publication-grade high-resolution figures (300 DPI) have been successfully generated from the pre-trained Path A (XGBoost) and Path B (Deep Autoencoder) models on actual test datasets.

---

## 📊 Summary of Generated Figures

| Figure # | File Path | Target Section | Description / Key Metric |
| :--- | :--- | :--- | :--- |
| **Figure 1** | [`reports/figures/fig1_confusion_matrix.png`](file:///c:/CyberGuard/reports/figures/fig1_confusion_matrix.png) | Experimental Evaluation | Multi-Class Confusion Matrix for Path A Signature Classifier. |
| **Figure 2** | [`reports/figures/fig2_roc_curves_path_a.png`](file:///c:/CyberGuard/reports/figures/fig2_roc_curves_path_a.png) | Path A Performance | Multi-class One-vs-Rest (OvR) ROC Curves (AUC per class). |
| **Figure 3** | [`reports/figures/fig3_precision_recall_curves_path_a.png`](file:///c:/CyberGuard/reports/figures/fig3_precision_recall_curves_path_a.png) | Imbalance Analysis | Precision-Recall Curves demonstrating resilience under class imbalance. |
| **Figure 4** | [`reports/figures/fig4_per_class_metrics_path_a.png`](file:///c:/CyberGuard/reports/figures/fig4_per_class_metrics_path_a.png) | Model Performance | Grouped Bar Chart of Precision, Recall, and F1-Score per class. |
| **Figure 5** | [`reports/figures/fig5_feature_importance_path_a.png`](file:///c:/CyberGuard/reports/figures/fig5_feature_importance_path_a.png) | Interpretability & XAI | Top-15 XGBoost feature importances (Gini reduction weights). |
| **Figure 6** | [`reports/figures/fig6_reconstruction_error_dist_path_b.png`](file:///c:/CyberGuard/reports/figures/fig6_reconstruction_error_dist_path_b.png) | Zero-Day Detection | Autoencoder Reconstruction MSE distribution (Benign vs. Zero-Day) with Threshold $T = 0.4045$. |
| **Figure 7** | [`reports/figures/fig7_roc_curve_path_b.png`](file:///c:/CyberGuard/reports/figures/fig7_roc_curve_path_b.png) | Zero-Day Evaluation | Binary Anomaly Detection ROC Curve for Path B Autoencoder. |
| **Figure 8** | [`reports/figures/fig8_dataset_class_distribution.png`](file:///c:/CyberGuard/reports/figures/fig8_dataset_class_distribution.png) | Dataset & Setup | Class distribution breakdown across Train, Test, and Zero-Day sets. |
| **Figure 9** | [`reports/figures/fig9_shap_feature_attribution.png`](file:///c:/CyberGuard/reports/figures/fig9_shap_feature_attribution.png) | Explainable AI (XAI) | SHAP-style local feature attributions for a sample malicious network flow. |
| **Figure 10** | [`reports/figures/fig10_autoencoder_latent_manifold.png`](file:///c:/CyberGuard/reports/figures/fig10_autoencoder_latent_manifold.png) | Zero-Day Detection | Autoencoder bottleneck latent space projection (2D PCA) and feature reconstruction distortion breakdown. |

---

## 📑 LaTeX Figure Insertion Snippets

### Figure 9: SHAP Local Feature Attribution
```latex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.48\textwidth]{figures/fig9_shap_feature_attribution.png}
  \caption{SHAP-style local feature attributions ($\phi$) for an intercepted DoS SYN flood network flow. Red bars push the model toward an attack verdict, while green bars favor benign traffic.}
  \label{fig:shap_local_attribution}
\end{figure}
```

### Figure 10: Path B Autoencoder Latent Manifold & Feature Distortion
```latex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.48\textwidth]{figures/fig10_autoencoder_latent_manifold.png}
  \caption{Path B Deep Autoencoder analysis: (A) 2D PCA projection of the 8-dimensional bottleneck latent space separating benign baseline traffic from zero-day anomaly outliers, and (B) per-feature reconstruction error distortion breakdown highlighting features impacted during zero-day evasion.}
  \label{fig:path_b_latent_manifold}
\end{figure}
```

### Figure 1: Confusion Matrix
```latex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.48\textwidth]{figures/fig1_confusion_matrix.png}
  \caption{Multi-class confusion matrix for Path A (XGBoost) signature classification across benign traffic and 5 distinct intrusion vectors.}
  \label{fig:confusion_matrix}
\end{figure}
```

### Figure 2: Multi-Class ROC Curves
```latex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.48\textwidth]{figures/fig2_roc_curves_path_a.png}
  \caption{One-vs-Rest Receiver Operating Characteristic (ROC) curves demonstrating multi-class threat discrimination performance across all targeted signatures.}
  \label{fig:roc_path_a}
\end{figure}
```

### Figure 3: Precision-Recall Curves
```latex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.48\textwidth]{figures/fig3_precision_recall_curves_path_a.png}
  \caption{Precision-Recall curves evaluating classification robustness under realistic network traffic class imbalance.}
  \label{fig:pr_curves}
\end{figure}
```

### Figure 6: Zero-Day Reconstruction Error Distribution
```latex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.48\textwidth]{figures/fig6_reconstruction_error_dist_path_b.png}
  \caption{Log-scale reconstruction MSE distribution comparing benign baseline traffic against novel zero-day evasive attacks evaluated by Path B (Deep Autoencoder). Dynamic threshold $T = 0.4045$ separates normal telemetry from anomalous intrusions.}
  \label{fig:path_b_recon}
\end{figure}
```
