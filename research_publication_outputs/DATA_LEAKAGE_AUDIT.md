# DATA LEAKAGE AND EXPERIMENTAL BIAS AUDIT REPORT

**Project:** CyberGuard AI Intrusion Detection System  
**Audit Focus:** Train/Test Overlap, Feature Leakage, and Synthetic Boundary Determinism  
**Audit Status:** Complete  

---

## 1. Objective of Data Leakage Audit

A recurring issue in machine learning cybersecurity publications is artificially inflated performance metrics (e.g. 99% - 100% accuracy). The primary objective of this audit was to investigate whether the observed 100% test accuracy on Path A (XGBoost) stems from:
1. Target or feature leakage during preprocessing.
2. Identical record overlap between training and testing splits.
3. Information sharing between feature extraction and label encoding.
4. Overly deterministic parametric generation in the synthetic generator.

---

## 2. Leakage Dimension Analysis

### A. Record Overlap Analysis
- **Method:** Exact tuple matching across all 18 feature dimensions ($|\mathcal{X}_{\text{train}} \cap \mathcal{X}_{\text{test}}|$).
- **Audit Findings:**
  - `train_known_traffic.csv`: 10,800 rows.
  - `test_known_traffic.csv`: 3,600 rows.
  - **Identical Overlapping Records:** **0**.
  - **Internal Duplicates in Train:** **0**.
  - **Internal Duplicates in Test:** **0**.
- **Conclusion:** There is no literal data contamination or copy-paste record leakage between the splits.

### B. Preprocessing & Scaling Leakage
- **Method:** Verification of `fit` vs. `transform` boundaries in `DataPreprocessor`.
- **Audit Findings:**
  - `scaler.fit()` is executed strictly on `df_train`.
  - The mean ($\boldsymbol{\mu}$) and standard deviation ($\boldsymbol{\sigma}$) of each feature were computed exclusively from the 10,800 training vectors.
  - Test vectors were transformed via `scaler.transform()` using the stored training statistics.
  - Target labels were excluded from the feature matrix prior to encoding (`cols = [c for c in df.columns if c not in ['label', 'is_attack']]`).
- **Conclusion:** Feature scaling adheres strictly to leak-free evaluation protocols.

### C. Synthetic Generation Boundary Determinism (The Root Cause of 100% Accuracy)
- **Method:** Distributional profiling of generated features per class in `SyntheticTrafficGenerator`.
- **Audit Findings:**
  While there is no record duplication, the synthetic data generator uses strict, deterministic parametric bounds that create completely non-overlapping geometric separations in the feature space:

| Feature | Benign Distribution | Attack Distribution | Degree of Separation |
| :--- | :--- | :--- | :--- |
| `failed_logins` | Strictly $0$ for all 7,200 samples | $\ge 5$ (range $[5, 24]$) for `Brute_Force_SSH` | **Complete separation** ($0$ vs. $\ge 5$) |
| `serror_rate` | Gamma/Beta $\mu = 0.0247, \max = 0.307$ | $[0.90, 1.00]$ for `DoS_SYN_Flood`; $[0.70, 1.00]$ for `Port_Scan` | **Complete separation** |
| `diff_srv_rate` | Beta $\mu = 0.048, \max = 0.520$ | $[0.85, 1.00]$ for `Port_Scan` | **Complete separation** |
| `count` & `srv_count` | Poisson $\mu = 4, \max = 14$ | $[180, 400]$ for `DDoS_HTTP_Flood`; $[250, 511]$ for `DoS_SYN_Flood` | **Complete separation** |
| `dst_host_count` | Uniform $[1, 99]$ | Constant $255$ for `DoS_SYN_Flood`, `DDoS_HTTP_Flood`, `Port_Scan` | **Complete separation** |

- **Forensic Diagnosis:**
  Because the generation rules define non-overlapping hyper-rectangles in $\mathbb{R}^{26}$, an axis-aligned tree-based model like XGBoost requires only 2 to 3 split decisions to isolate every attack class with 100% purity.
  The 100% test score is an artifact of the synthetic distribution design, not model superiority or training bug.

---

## 3. Mandatory Publication Disclosures

To preserve academic integrity and avoid rejection by Springer peer reviewers:
1. **Never claim 100% real-world detection.** Authors must explicitly state that the 100% accuracy reflects the model's ability to recover the deterministic synthetic generation rules.
2. **Document the zero-day blind spot:** While Path A achieves 100% accuracy on known synthetic patterns, it completely fails against novel zero-day patterns (misclassifying 100% of zero-day attacks with 98.7% average confidence). This contrast is the core scientific justification for Path B (Autoencoder) in the paper.

