# RESULTS AND DISCUSSION (RESEARCH PAPER DRAFT)

**Target Publication:** Springer LNCS / Cybersecurity and Machine Learning  
**Paper Title Section:** Section 4: Experimental Evaluation and Results Discussion  

---

## 4. Experimental Evaluation

In this section, we present an empirical evaluation of the **CyberGuard AI** dual-path framework. All experiments were conducted using the frozen preprocessor and trained models on an independent held-out evaluation dataset consisting of 3,600 network flow vectors, alongside an isolated set of 1,600 zero-day attack events.

### 4.1. Path A (XGBoost) Known-Attack Detection Performance

Table 4.1 summarizes the per-class and aggregated classification metrics evaluated across the 6 network traffic classes in the held-out test dataset.

#### Table 4.1: Path A Classification Performance on Independent Test Telemetry

| Threat Category | Class Support ($N_k$) | Precision | Recall | F1-Score | One-vs-Rest Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BENIGN** | 2,400 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Botnet_C2** | 242 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Brute_Force_SSH** | 241 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **DDoS_HTTP_Flood** | 234 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **DoS_SYN_Flood** | 239 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Port_Scan** | 244 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Macro Average** | **3,600** | **1.0000** | **1.0000** | **1.0000** | — |
| **Weighted Average** | **3,600** | **1.0000** | **1.0000** | **1.0000** | — |
| **Overall Model Accuracy** | — | — | — | — | **1.0000 (100.0%)** |

As depicted in **Figure 11** (`fig11_overall_classification_performance.png`), the overall system achieves 1.0000 across Accuracy, Macro Precision, Macro Recall, and Macro F1-Score. The corresponding confusion matrix demonstrates that zero false positives and zero false negatives occurred across all 3,600 test sessions.

#### Scientific Discussion on Laboratory Simulation Boundaries:
It is critical to contextualize these results within the experimental simulation framework. As revealed in our data leakage audit, the synthetic telemetry generator assigns distinct parametric intervals to known attack vectors (e.g., `failed_logins` strictly $\ge 5$ for brute force, and `serror_rate` $\ge 0.90$ for SYN flooding). Consequently, the decision tree ensemble in XGBoost easily resolves the decision boundaries, resulting in 100% classification accuracy on this benchmark. 

While this establishes the capacity of the model to learn and reproduce deterministic intrusion signatures, these scores represent an idealized simulation baseline and cannot be directly equated with wild network environments, where evasion and packet jitter introduce label noise.

---

### 4.2. Path B (Deep Autoencoder) Zero-Day Anomaly Detection

Path B was designed specifically to address the fatal limitation of supervised classification: the inability to detect novel or mutated exploits. The Deep Autoencoder was trained strictly on 7,200 benign flows, establishing a latent representation manifold of normal traffic.

The anomaly detection threshold was calibrated at $\tau = 0.40390$ based on the 98.5th percentile of benign reconstruction errors. When evaluated on the test set:
- **Benign Baseline Test (2,400 flows):** Mean reconstruction error was $\mathcal{L}_{\text{MSE}} = 0.06875$. The empirical False Positive Rate (FPR) was **1.12%** (27 false alarms out of 2,400 flows).
- **Novel Zero-Day Traffic (1,600 flows):**
  - `ZeroDay_AI_Evasion_Tunnel` (776 flows): Mean $\mathcal{L}_{\text{MSE}} = 271.4649$ (Detection rate: **100.0%**).
  - `ZeroDay_Polymorphic_Exfiltration` (824 flows): Mean $\mathcal{L}_{\text{MSE}} = 4,171.6665$ (Detection rate: **100.0%**).
  - Overall Zero-Day Discovery Rate: **100.0%**.

---

### 4.3. The Architectural Necessity of Decision Fusion

A central scientific contribution of this study is demonstrating why supervised models alone are insufficient for modern perimeter security. When the 1,600 zero-day attacks were fed into Path A (XGBoost):
1. **Severe Overconfidence Failure:** Path A misclassified 824 zero-day events (51.5%) as `Botnet_C2` and 776 events (48.5%) as `BENIGN`.
2. **Path A Confidence:** The average classification confidence of Path A on these unknown attacks was **98.74%**, with 100% of samples exceeding the confidence threshold $\theta_{\text{conf}} = 0.70$.
3. **Hybrid Triage Solution:** By routing network flows through the dual-path confidence-gated fusion engine, flows exhibiting high reconstruction error ($\mathcal{L}_{\text{MSE}} \gg \tau$) are flagged for Tier-2 SOC inspection and XAI feature decomposition, preventing zero-day bypass.

---

### 4.4. Computational Latency and Deployment Feasibility

All models demonstrate low inference overhead:
- **Path A (XGBoost):** $\approx 0.85$ ms per flow vector.
- **Path B (Autoencoder):** $\approx 1.95$ ms per flow vector.
- **Combined Hybrid Pipeline:** $\approx 2.80$ ms per flow vector, comfortably meeting high-throughput line-rate network requirements ($> 350$ flows/second on single CPU core).

