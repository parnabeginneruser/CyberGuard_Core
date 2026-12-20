"""
Real-world benchmark dataset loaders for CyberGuard AI.

Expects raw files in:
  - data/raw/NSL-KDD/KDDTrain+.txt, KDDTest+.txt
  - data/raw/CICIDS2017/*.csv
  - data/raw/UNSW-NB15/UNSW-NB15_1.csv .. UNSW-NB15_4.csv, NUSW-NB15_features.csv

Never falls back to synthetic data. Raises FileNotFoundError with exact missing paths.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NSL_KDD_COLUMNS: List[str] = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty",
]

NSL_KDD_CAT_COLS = ["protocol_type", "service", "flag"]

NSL_KDD_ATTACK_MAP: Dict[str, str] = {
    "normal": "normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "mailbomb": "DoS", "apache2": "DoS", "processtable": "DoS",
    "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "worm": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "httptunnel": "U2R", "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}


def load_nsl_kdd_raw(raw_dir: Path = Path("data/raw/NSL-KDD")) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw KDDTrain+.txt and KDDTest+.txt and verify they exist."""
    train_path = raw_dir / "KDDTrain+.txt"
    test_path = raw_dir / "KDDTest+.txt"
    missing = [str(p) for p in (train_path, test_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing NSL-KDD file(s): {missing}. "
            "Download KDDTrain+.txt and KDDTest+.txt into data/raw/NSL-KDD/."
        )

    df_train = pd.read_csv(train_path, names=NSL_KDD_COLUMNS, header=None)
    df_test = pd.read_csv(test_path, names=NSL_KDD_COLUMNS, header=None)

    for df in (df_train, df_test):
        df["label_raw"] = df["label"].astype(str).str.strip().str.lower()
        df["category"] = df["label_raw"].map(NSL_KDD_ATTACK_MAP).fillna("Unknown")

    return df_train, df_test


def prepare_nsl_kdd(
    raw_dir: Path = Path("data/raw/NSL-KDD"),
    zero_day_classes: Tuple[str, ...] = ("U2R",),
    val_size: float = 0.15,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    Prepare NSL-KDD with:
      1. Duplicate removal BEFORE splitting.
      2. Hold out zero_day_classes from training/validation.
      3. Stratified train/val split from KDDTrain+; KDDTest+ as held-out test.
      4. One-hot encode protocol_type, service, flag (fit on train only).
      5. StandardScaler fit on train only (no leakage).
    """
    df_train_raw, df_test_raw = load_nsl_kdd_raw(raw_dir)
    raw_train_rows = len(df_train_raw)
    raw_test_rows = len(df_test_raw)

    feat_cols = [c for c in NSL_KDD_COLUMNS if c not in ("label", "difficulty")]
    num_cols = [c for c in feat_cols if c not in NSL_KDD_CAT_COLS]

    # Remove duplicates before splitting
    df_train_all = df_train_raw.drop_duplicates(subset=feat_cols + ["category"]).reset_index(drop=True)
    df_test_all = df_test_raw.drop_duplicates(subset=feat_cols + ["category"]).reset_index(drop=True)

    # Separate zero-day classes from train
    is_zd_train = df_train_all["category"].isin(zero_day_classes)
    df_known_train = df_train_all[~is_zd_train].reset_index(drop=True)

    # Stratified train / val split
    df_tr, df_val = train_test_split(
        df_known_train,
        test_size=val_size,
        random_state=random_state,
        stratify=df_known_train["category"],
    )
    df_tr = df_tr.reset_index(drop=True)
    df_val = df_val.reset_index(drop=True)

    # Fit encoder & scaler on training split ONLY
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    scaler = StandardScaler()

    def _transform(df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        if fit:
            cat_arr = ohe.fit_transform(df[NSL_KDD_CAT_COLS])
            num_arr = scaler.fit_transform(df[num_cols].astype(np.float64))
        else:
            cat_arr = ohe.transform(df[NSL_KDD_CAT_COLS])
            num_arr = scaler.transform(df[num_cols].astype(np.float64))
        return np.hstack([num_arr, cat_arr]).astype(np.float32)

    X_train = _transform(df_tr, fit=True)
    X_val = _transform(df_val, fit=False)
    X_test = _transform(df_test_all, fit=False)

    # Also build combined zero-day evaluation slice from KDDTest+ (plus held-out train ZD)
    df_zd_test = df_test_all[df_test_all["category"].isin(zero_day_classes)].reset_index(drop=True)
    X_zd_test = _transform(df_zd_test, fit=False) if len(df_zd_test) > 0 else np.empty((0, X_train.shape[1]), dtype=np.float32)

    known_classes = sorted(df_tr["category"].unique().tolist())
    cat_to_idx = {c: i for i, c in enumerate(known_classes)}

    y_train = df_tr["category"].map(cat_to_idx).values
    y_val = df_val["category"].map(cat_to_idx).values
    y_test_cat = df_test_all["category"].values
    y_test_binary = (df_test_all["category"] != "normal").astype(int).values

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test_cat": y_test_cat,
        "y_test_binary": y_test_binary,
        "X_zd_test": X_zd_test,
        "y_zd_test_cat": df_zd_test["category"].values if len(df_zd_test) > 0 else np.array([]),
        "known_classes": known_classes,
        "zero_day_classes": list(zero_day_classes),
        "stats": {
            "raw_train_rows": raw_train_rows,
            "raw_test_rows": raw_test_rows,
            "dedup_train_rows": len(df_train_all),
            "dedup_test_rows": len(df_test_all),
            "train_split_rows": len(df_tr),
            "val_split_rows": len(df_val),
            "zero_day_train_excluded": int(is_zd_train.sum()),
            "zero_day_test_rows": len(df_zd_test),
            "n_features_after_ohe": int(X_train.shape[1]),
            "train_class_counts": df_tr["category"].value_counts().to_dict(),
            "test_class_counts": df_test_all["category"].value_counts().to_dict(),
        },
    }
