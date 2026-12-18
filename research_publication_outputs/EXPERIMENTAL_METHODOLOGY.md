# EXPERIMENTAL METHODOLOGY: CyberGuard AI Architecture and Validation Protocol

**Author:** CyberGuard Research & Development Team  
**Evaluation Target:** Hybrid NIDS for Known Signatures and Zero-Day Anomaly Triage  
**Document Status:** Publication Protocol & Reproducibility Specification  

---

## 1. Experimental Environment and Configuration

- **Operating System:** Microsoft Windows 11 Enterprise (x86_64)
- **Programming Language:** Python 3.13.2
- **Core Libraries:**
  - `xgboost` (v2.1.4)
  - `scikit-learn` (v1.6.1)
  - `tensorflow` (v2.19.0)
  - `pandas` (v2.2.3)
  - `numpy` (v2.2.3)
  - `joblib` (v1.4.2)
  - `matplotlib` (v3.10.1) & `seaborn` (v0.13.2)
- **Hardware Profile:** Multi-core x86_64 CPU, CPU float32 standard execution (oneDNN enabled).

---

## 2. Dataset Partitioning and Separation Protocol

The telemetry dataset consists of flow vectors representing network sessions. Data generation follows the synthetic simulation protocol implemented in `SyntheticTrafficGenerator`:

1. **Training Dataset (`train_known_traffic.csv`):**
   - **Total Records:** 10,800 network flows.
   - **Composition:** 7,200 Benign baseline flows (66.7%), and 3,600 known attack flows evenly distributed across 5 classes (702 to 731 samples each).
   - **Role:** Supervised training of Path A XGBoost classifier; benign subset (7,200 flows) used for training Path B Deep Autoencoder.
2. **Independent Held-Out Test Dataset (`test_known_traffic.csv`):**
   - **Total Records:** 3,600 network flows.
   - **Composition:** 2,400 Benign flows (66.7%), and 1,200 known attack flows across the 5 known classes (234 to 244 samples each).
   - **Zero-Overlap Guarantee:** Audit confirmed 0 duplicate feature vectors between train and test splits ($|\mathcal{X}_{\text{train}} \cap \mathcal{X}_{\text{test}}| = 0$).
3. **Isolated Zero-Day Anomaly Evaluation Dataset (`test_zero_day_attacks.csv`):**
   - **Total Records:** 1,600 novel attack flows.
   - **Composition:** 824 `ZeroDay_Polymorphic_Exfiltration` flows and 776 `ZeroDay_AI_Evasion_Tunnel` flows.
   - **Isolation Guarantee:** Zero-day attack categories were completely omitted from both Path A and Path B training phases.

---

## 3. Data Preprocessing Pipeline

The feature extraction and standardization follow a frozen, leak-free pipeline:

1. **Feature Separation:**
   - 15 continuous and discrete numeric features (e.g., `flow_duration`, `packet_rate`, `byte_rate`, `serror_rate`, `dst_host_count`).
   - 3 categorical features: `protocol_type` ($\in \{\text{TCP, UDP, ICMP}\}$), `service` ($\in \{\text{http, ssl, dns, ssh, smtp, other}\}$), and `flag` ($\in \{\text{SF, S0, REJ, RSTO, SH}\}$).
2. **Encoding & Standardization:**
   - One-hot encoding transforms the 3 categorical attributes into 11 binary dummy columns, yielding an expanded feature space of $d = 26$ dimensions.
   - A `StandardScaler` is fitted **strictly on the training feature matrix** to compute $\boldsymbol{\mu}_{\text{train}}$ and $\boldsymbol{\sigma}_{\text{train}}$.
   - Test and zero-day sets are normalized using the stored training parameters:
     $$\mathbf{x}_{\text{norm}} = \frac{\mathbf{x} - \boldsymbol{\mu}_{\text{train}}}{\boldsymbol{\sigma}_{\text{train}}}$$

---

## 4. Model Architectures & Hyperparameters

### Path A: Known-Attack Classifier (XGBoost)
- **Algorithm:** Gradient Boosted Decision Trees (`XGBClassifier`)
- **Objective:** `multi:softprob` ($K = 6$ classes)
- **Tree Method:** `hist`
- **Number of Estimators ($M$):** 150 trees
- **Maximum Depth ($D_{\max}$):** 6
- **Learning Rate ($\eta$):** 0.08
- **Subsample Ratio:** 0.85
- **Column Sample by Tree:** 0.85
- **Evaluation Metric:** Multi-class cross-entropy (`mlogloss`)

### Path B: Zero-Day Anomaly Detector (Deep Autoencoder)
- **Architecture:** Symmetric bottleneck multilayer perceptron:
  $$\text{Input}(26) \to \text{Dense}(20, \text{LeakyReLU}) \to \text{Dense}(14, \text{LeakyReLU}) \to \text{Dense}(8, \text{Linear}) \to \text{Dense}(14, \text{LeakyReLU}) \to \text{Dense}(20, \text{LeakyReLU}) \to \text{Dense}(26, \text{Linear})$$
- **Loss Function:** Mean Squared Reconstruction Error:
  $$\mathcal{L}_{\text{MSE}}(\mathbf{x}, \mathbf{\hat{x}}) = \frac{1}{d} \sum_{j=1}^{d} (x_j - \hat{x}_j)^2$$
- **Optimization:** Adam ($\alpha = 0.001$, batch size = 64, epochs = 35)
- **Threshold Calibration:**
  $$\tau = \max\left(\text{Percentile}_{98.5}(\mathcal{L}_{\text{benign}}), \mu_{\text{benign}} + 3\sigma_{\text{benign}}\right) = 0.40390$$

---

## 5. Evaluation Protocol and Multi-Class Metrics

In accordance with strict scientific publication standards:
- **Accuracy:** Overall system accuracy is computed as a single metric:
  $$\text{Accuracy} = \frac{\sum_{k=1}^{K} \text{TP}_k}{N_{\text{total}}}$$
  *(No separate "macro" or "weighted" accuracy is reported, avoiding mathematical distortion).*
- **Macro-Averaged Metrics:** Equal weighting per threat class:
  $$\text{Macro Precision} = \frac{1}{K} \sum_{k=1}^K \text{Precision}_k, \quad \text{Macro Recall} = \frac{1}{K} \sum_{k=1}^K \text{Recall}_k, \quad \text{Macro F1} = \frac{1}{K} \sum_{k=1}^K \text{F1}_k$$
- **Weighted-Averaged Metrics:** Proportional to class support $N_k$:
  $$\text{Weighted F1} = \sum_{k=1}^K \left(\frac{N_k}{N_{\text{total}}}\right) \text{F1}_k$$
- **One-vs-Rest (OvR) Accuracy:** For each class $k$, $\text{Acc}_k = \frac{\text{TP}_k + \text{TN}_k}{N_{\text{total}}}$.

