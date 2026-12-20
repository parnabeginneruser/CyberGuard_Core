"""
Stage 1: Real NSL-KDD evaluation runner for CyberGuard AI.

Runs:
  - Path A: Random Forest, XGBoost, SVM (LinearSVC calibrated on train split)
  - Path B (trained on 'normal' only): Isolation Forest, Shallow Autoencoder, Deep Autoencoder
  - Fusion: weighted score S = alpha*(1-P_benign) + (1-alpha)*anomaly_norm
            and confidence-gated rule (theta_conf=0.60, tau = max(P98.5, mu + 3*sigma))
  - Saves all real metrics, config, and seed to results/nsl_kdd.json.
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPRegressor
from sklearn.svm import LinearSVC
import xgboost as xgb

from src.datasets import prepare_nsl_kdd
from src.fusion import (
    compute_threshold_tau,
    confidence_gated_verdict,
    weighted_fusion_score,
)

RANDOM_STATE = 42
THETA_CONF = 0.60
ALPHA = 0.50
RESULTS_PATH = Path("results/nsl_kdd.json")


def _binary_metrics(y_true_bin: np.ndarray, y_pred_bin: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    tn = int(np.sum((y_true_bin == 0) & (y_pred_bin == 0)))
    fp = int(np.sum((y_true_bin == 0) & (y_pred_bin == 1)))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    auc = float(roc_auc_score(y_true_bin, scores)) if len(np.unique(y_true_bin)) > 1 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true_bin, y_pred_bin)), 4),
        "precision": round(float(precision_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "fpr": round(fpr, 4),
        "roc_auc": round(auc, 4),
    }


def _flag_perfect(name: str, metrics: Dict[str, float], flags: list) -> None:
    if metrics.get("accuracy", 0.0) >= 1.0:
        flags.append(f"WARNING: {name} achieved 100% accuracy — investigate leakage or trivial separability.")


def main() -> None:
    t0 = time.time()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = prepare_nsl_kdd(zero_day_classes=("U2R",), val_size=0.15, random_state=RANDOM_STATE)

    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]
    X_test = data["X_test"]
    y_test_cat = data["y_test_cat"]
    y_test_bin = data["y_test_binary"]
    known_classes = data["known_classes"]
    zd_classes = data["zero_day_classes"]
    benign_idx = known_classes.index("normal")
    zd_mask = np.isin(y_test_cat, zd_classes)

    print(f"NSL-KDD loaded: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}, zd_test={int(zd_mask.sum())}")

    flags = []
    path_a_models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.85,
            colsample_bytree=0.85,
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "SVM_LinearSVC_Calibrated": CalibratedClassifierCV(
            LinearSVC(C=1.0, max_iter=3000, random_state=RANDOM_STATE),
            cv=3,
        ),
    }

    path_a_results = {}
    path_a_preds = {}
    for name, clf in path_a_models.items():
        print(f"Training Path A: {name}...")
        clf.fit(X_train, y_train)
        proba = clf.predict_proba(X_test)
        pred_idx = np.argmax(proba, axis=1)
        p_benign = proba[:, benign_idx]
        p_attack = 1.0 - p_benign
        pred_bin = (pred_idx != benign_idx).astype(int)

        metrics = _binary_metrics(y_test_bin, pred_bin, p_attack)
        metrics["zero_day_detection_rate"] = round(float(pred_bin[zd_mask].mean()), 4) if zd_mask.any() else 0.0
        _flag_perfect(name, metrics, flags)
        path_a_results[name] = metrics
        path_a_preds[name] = {
            "pred_class": np.array([known_classes[i] for i in pred_idx]),
            "max_prob": np.max(proba, axis=1),
            "p_benign": p_benign,
        }
        print(f"  {name}: acc={metrics['accuracy']} f1={metrics['f1']} fpr={metrics['fpr']} zd_det={metrics['zero_day_detection_rate']}")

    # Path B: train on benign ('normal') only
    X_tr_benign = X_train[y_train == benign_idx]
    X_val_benign = X_val[y_val == benign_idx]

    path_b_results = {}
    path_b_scores = {}

    print("Training Path B: IsolationForest...")
    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=RANDOM_STATE, n_jobs=-1)
    iso.fit(X_tr_benign)
    val_s_iso = -iso.score_samples(X_val_benign)
    test_s_iso = -iso.score_samples(X_test)
    tau_iso = compute_threshold_tau(val_s_iso)
    pred_iso = (test_s_iso > tau_iso).astype(int)
    m_iso = _binary_metrics(y_test_bin, pred_iso, test_s_iso)
    m_iso["tau"] = round(tau_iso, 6)
    m_iso["zero_day_detection_rate"] = round(float(pred_iso[zd_mask].mean()), 4) if zd_mask.any() else 0.0
    _flag_perfect("IsolationForest", m_iso, flags)
    path_b_results["IsolationForest"] = m_iso
    path_b_scores["IsolationForest"] = (test_s_iso, val_s_iso, tau_iso)
    print(f"  IsolationForest: acc={m_iso['accuracy']} f1={m_iso['f1']} fpr={m_iso['fpr']} zd_det={m_iso['zero_day_detection_rate']}")

    for ae_name, hidden in [
        ("Autoencoder_Shallow", (32,)),
        ("Autoencoder_Deep", (64, 32, 16, 32, 64)),
    ]:
        print(f"Training Path B: {ae_name}...")
        ae = MLPRegressor(
            hidden_layer_sizes=hidden,
            activation="relu",
            max_iter=30,
            early_stopping=True,
            random_state=RANDOM_STATE,
        )
        ae.fit(X_tr_benign, X_tr_benign)
        val_err = np.mean(np.square(X_val_benign - ae.predict(X_val_benign)), axis=1)
        test_err = np.mean(np.square(X_test - ae.predict(X_test)), axis=1)
        tau_ae = compute_threshold_tau(val_err)
        pred_ae = (test_err > tau_ae).astype(int)
        m_ae = _binary_metrics(y_test_bin, pred_ae, test_err)
        m_ae["tau"] = round(tau_ae, 6)
        m_ae["zero_day_detection_rate"] = round(float(pred_ae[zd_mask].mean()), 4) if zd_mask.any() else 0.0
        _flag_perfect(ae_name, m_ae, flags)
        path_b_results[ae_name] = m_ae
        path_b_scores[ae_name] = (test_err, val_err, tau_ae)
        print(f"  {ae_name}: acc={m_ae['accuracy']} f1={m_ae['f1']} fpr={m_ae['fpr']} zd_det={m_ae['zero_day_detection_rate']}")

    # Fusion: pair XGBoost (Path A) with Deep Autoencoder (Path B)
    xa = path_a_preds["XGBoost"]
    test_err_d, val_err_d, tau_d = path_b_scores["Autoencoder_Deep"]
    # Normalize anomaly score to [0, 1] using train/val benign 99.5th percentile cap
    cap = float(max(np.percentile(val_err_d, 99.5), tau_d, 1e-6))
    anom_norm = np.clip(test_err_d / cap, 0.0, 1.0)
    val_anom_norm = np.clip(val_err_d / cap, 0.0, 1.0)

    # 1. Weighted fusion
    w_scores = weighted_fusion_score(xa["p_benign"], anom_norm, alpha=ALPHA)
    w_thresh = 0.50
    w_pred = (w_scores >= w_thresh).astype(int)
    m_weighted = _binary_metrics(y_test_bin, w_pred, w_scores)
    m_weighted["zero_day_detection_rate"] = round(float(w_pred[zd_mask].mean()), 4) if zd_mask.any() else 0.0
    m_weighted["alpha"] = ALPHA
    m_weighted["threshold"] = w_thresh
    _flag_perfect("Fusion_Weighted", m_weighted, flags)

    # 2. Confidence-gated fusion
    cg_pred = np.array([
        1 if confidence_gated_verdict(
            pred_class=str(xa["pred_class"][i]),
            max_prob=float(xa["max_prob"][i]),
            anomaly_score=float(test_err_d[i]),
            tau=tau_d,
            theta_conf=THETA_CONF,
            benign_label="normal",
        )["is_attack"] else 0
        for i in range(len(X_test))
    ])
    m_cg = _binary_metrics(y_test_bin, cg_pred, w_scores)
    m_cg["zero_day_detection_rate"] = round(float(cg_pred[zd_mask].mean()), 4) if zd_mask.any() else 0.0
    m_cg["theta_conf"] = THETA_CONF
    m_cg["tau"] = round(tau_d, 6)
    _flag_perfect("Fusion_ConfidenceGated", m_cg, flags)

    payload = {
        "dataset": "NSL-KDD",
        "source_urls": {
            "KDDTrain+.txt": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTrain%2B.txt",
            "KDDTest+.txt": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTest%2B.txt",
        },
        "config": {
            "random_state": RANDOM_STATE,
            "val_size": 0.15,
            "zero_day_classes": zd_classes,
            "theta_conf": THETA_CONF,
            "alpha": ALPHA,
            "svm_implementation": "CalibratedClassifierCV(LinearSVC(C=1.0), cv=3) on full training split",
            "autoencoder_implementation": "sklearn MLPRegressor symmetric bottleneck (max_iter=30, early_stopping=True)",
        },
        "dataset_stats": data["stats"],
        "path_a_models": path_a_results,
        "path_b_models": path_b_results,
        "fusion": {
            "weighted_score_XGB_DeepAE": m_weighted,
            "confidence_gated_XGB_DeepAE": m_cg,
        },
        "sanity_flags": flags,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {RESULTS_PATH} in {payload['elapsed_seconds']}s.")
    if flags:
        for fl in flags:
            print(fl)


if __name__ == "__main__":
    main()
