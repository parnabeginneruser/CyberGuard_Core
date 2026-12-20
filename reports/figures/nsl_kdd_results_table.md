# NSL-KDD (Real Dataset) Experimental Results

**Dataset:** NSL-KDD (`KDDTrain+.txt`: 125,973 raw / 125,964 dedup; `KDDTest+.txt`: 22,544 raw / 22,541 dedup)  
**Splits:** 107,025 Train / 18,887 Val / 22,541 Test (`122` features after one-hot encoding `protocol_type`, `service`, `flag`)  
**Zero-Day Hold-Out:** `U2R` (`52` excluded from train, `200` in `KDDTest+`)  
**Random Seed:** `42`

| Component / Model | Accuracy | Precision | Recall | F1-Score | FPR | ROC-AUC | Zero-Day (`U2R`) Det. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Path A)** | 0.7601 | 0.9681 | 0.5982 | 0.7395 | 0.0261 | 0.9577 | 1.5% |
| **XGBoost (Path A)** | 0.7867 | 0.9680 | 0.6466 | 0.7753 | 0.0282 | 0.9636 | 3.0% |
| **SVM `LinearSVC` cal. (Path A)** | 0.7602 | 0.9210 | 0.6330 | 0.7503 | 0.0718 | 0.8906 | 5.5% |
| **Isolation Forest (Path B)** | 0.7252 | 0.9894 | 0.5228 | 0.6841 | 0.0074 | 0.9444 | 12.0% |
| **Autoencoder Shallow (Path B)** | 0.4323 | 0.8696 | 0.0031 | 0.0062 | 0.0006 | 0.9300 | 10.5% |
| **Autoencoder Deep (Path B)** | 0.4325 | 0.9744 | 0.0030 | 0.0059 | 0.0001 | 0.9262 | 10.5% |
| **Fusion: Weighted (`alpha=0.5`)** | 0.7551 | 0.9679 | 0.5892 | 0.7325 | 0.0258 | 0.9567 | 10.5% |
| **Fusion: Conf-Gated (`theta=0.60`)** | 0.7882 | 0.9680 | 0.6493 | 0.7772 | 0.0283 | 0.9567 | 13.5% |
