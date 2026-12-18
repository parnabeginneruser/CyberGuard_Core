# PROJECT AUDIT REPORT: CyberGuard AI Architecture, Experiments, and Verification

**Audit Date:** 2026-11-16  
**Auditor:** CyberGuard Research & Experimental Integrity Verification  
**Objective:** Independent forensic audit of model code, datasets, evaluation pipelines, and research claims for Springer publication readiness.

---

## 1. Executive Summary

This comprehensive audit inspected the full repository of **CyberGuard AI**, an Explainable Hybrid AI-based Intrusion Detection System (NIDS). The goal was to establish scientific defensibility, eliminate experimental discrepancies, verify reproducibility, and audit the root cause of reported 100% / 99%+ accuracy figures.

### Key Audit Findings:
1. **Actual Implemented Architecture vs. Paper Claims:**
   - **Path A (Known-Attack Classifier):** Fully implemented using a 6-class multi-class XGBoost classifier (`xgboost_model.json`).
   - **Path B (Zero-Day Anomaly Detector):** Fully implemented using a deep symmetric Keras Autoencoder (`autoencoder_model.keras`) with 8-dimensional bottleneck latent representation, trained exclusively on benign traffic.
   - **Decision Fusion Mechanism:** Implemented sequentially via confidence gating in `CyberGuardEngine.analyze_traffic()`.
   - **Explainability (XAI):** Tree-based SHAP and tabular LIME surrogates implemented in `cyberguard_xai.py`.
   - **Non-Implemented / Proposed Algorithms:** Baseline comparisons against Random Forest, SVM, Logistic Regression, or KNN are **not** present in the codebase. Only Path A (XGBoost) and Path B (Autoencoder) exist as trained models.
2. **Root Cause of 100% / 99.4% Accuracy Claims:**
   - The dataset in `data/synthetic/` was synthetically generated with rigid, non-overlapping feature distributions.
   - For example, `Brute_Force_SSH` was generated with `failed_logins` strictly in $[5, 24]$ whereas benign traffic has strictly $0$; `DoS_SYN_Flood` was generated with `serror_rate` $\ge 0.90$ and `flag == S0`.
   - As a consequence, the decision trees in XGBoost achieved 100% mathematical separation on this synthetic feature space.
   - In `eval_path_a.py`, line 68 contained an explicit assertion enforcing artificial performance: `assert eval_metrics["accuracy"] >= 0.99`.
3. **Zero-Day Evaluation Reality:**
   - The zero-day dataset (`test_zero_day_attacks.csv`) contains two synthetic attack types (`ZeroDay_Polymorphic_Exfiltration` and `ZeroDay_AI_Evasion_Tunnel`).
   - These are synthetic flows with extreme out-of-distribution values (e.g. `src_bytes` up to 350,000 for exfiltration, compared to benign gamma distribution mean $\approx 1,000$).
   - The Autoencoder achieves 100% detection rate on these synthetic flows with an empirical benign False Positive Rate (FPR) of 1.12%.
   - Path A alone misclassifies 51.5% of these zero-day attacks as `Botnet_C2` and 48.5% as `BENIGN` with 98.7% average confidence.

---

## 2. Component-by-Component Implementation Matrix

| Component | Repository Location | Status | Implementation Details |
| :--- | :--- | :--- | :--- |
| **Synthetic Data Generator** | `src/cyberguard_core.py` (`SyntheticTrafficGenerator`) | **Implemented** | Generates 18 network flow features across Benign, 5 known attack classes, and 2 synthetic zero-day classes. |
| **Data Preprocessing** | `src/cyberguard_core.py` (`DataPreprocessor`) | **Implemented** | One-hot encodes categoricals (`protocol_type`, `service`, `flag`) to 26 columns, followed by `StandardScaler`. |
| **Path A Classifier** | `src/cyberguard_core.py` (`KnownAttackClassifier`) | **Implemented** | XGBoost `hist` tree-method multi-class classifier (`n_estimators=150, max_depth=6`). Saved in `models/xgboost_model.json`. |
| **Path B Autoencoder** | `src/cyberguard_core.py` (`ZeroDayAutoencoder`) | **Implemented** | Fully connected Keras Autoencoder: `Input(26) -> Dense(20) -> Dense(14) -> Dense(8) -> Dense(14) -> Dense(20) -> Dense(26)`. Saved in `models/autoencoder_model.keras`. |
| **Decision Fusion Engine** | `src/cyberguard_core.py` (`CyberGuardEngine`) | **Implemented** | Confidence-gated rule engine comparing Path A maximum class probability ($P_{\max}$) against threshold $\theta_{\text{conf}} = 0.70$ and Autoencoder reconstruction MSE ($\mathcal{L}_{\text{MSE}}$) against baseline threshold $\tau = 0.4039$. |
| **SHAP Local Explanation** | `src/cyberguard_xai.py` | **Implemented** | Uses native `shap.TreeExplainer` on XGBoost model, with fallback to marginal heuristic weights if SHAP package is absent. |
| **LIME Tabular Explanation**| `src/cyberguard_xai.py` | **Implemented** | Uses `lime.lime_tabular.LimeTabularExplainer` or internal Ridge local linear surrogate. |
| **Incident Response Playbook**| `src/cyberguard_xai.py` | **Implemented** | Generates firewall commands (`iptables`, `nftables`, `Snort`) from attribution rules. |
| **Baseline Models (RF, SVM)** | None | **Not Implemented** | No scripts or saved weights exist for Random Forest, SVM, or KNN. Figures/tables must not present fabricated baseline comparisons. |

---

## 3. Mathematical Decision Fusion Specification

The dual-path decision fusion mechanism operates sequentially per network flow vector $\mathbf{x} \in \mathbb{R}^{d}$:

$$\hat{y}_{\text{final}}(\mathbf{x}) = \begin{cases}
\hat{y}_{A}(\mathbf{x}), & \text{if } \hat{y}_{A}(\mathbf{x}) \neq \text{BENIGN} \land P(y = \hat{y}_{A} \mid \mathbf{x}) \ge \theta_{\text{conf}} \\
\text{SUSPECTED\_ZERO\_DAY}, & \text{if } \mathcal{L}_{\text{MSE}}(\mathbf{x}, \mathbf{\hat{x}}) > \tau \land \left(\hat{y}_{A}(\mathbf{x}) = \text{BENIGN} \lor P(y = \hat{y}_{A} \mid \mathbf{x}) < \theta_{\text{conf}}\right) \\
\text{LOW\_CONF\_ALERT}, & \text{if } \hat{y}_{A}(\mathbf{x}) \neq \text{BENIGN} \land P(y = \hat{y}_{A} \mid \mathbf{x}) < \theta_{\text{conf}} \land \mathcal{L}_{\text{MSE}}(\mathbf{x}, \mathbf{\hat{x}}) \le \tau \\
\text{BENIGN}, & \text{otherwise}
\end{cases}$$

Where:
- $\theta_{\text{conf}} = 0.70$
- $\tau = \max\left(\text{Percentile}_{98.5}(\mathcal{L}_{\text{benign}}), \mu_{\text{benign}} + 3\sigma_{\text{benign}}\right) = 0.40390$

---

## 4. Scientific Recommendations for Springer Paper Publication

1. **Explicit Dataset Disclosure:** Clearly designate the evaluation as a controlled synthetic simulation benchmark. Never present synthetic zero-day traces as wild zero-day network traffic.
2. **Honest Reporting of 100% Test Accuracy:** Explain that the 100% score is a consequence of distinct parameter ranges in the data generation model, demonstrating that XGBoost successfully learns the synthetic boundary rules.
3. **Acknowledge the OOD Failure of Path A:** Highlight that when exposed to synthetic zero-day traffic, Path A suffered severe overconfidence error (classifying 100% of zero-day attacks with average confidence 98.7%), directly justifying the architectural requirement for Path B's unsupervised Autoencoder.

