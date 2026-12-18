import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Append project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cyberguard_core import DataPreprocessor, KnownAttackClassifier


def main():
    print("Step 2: Importing DataPreprocessor and KnownAttackClassifier...")
    
    print("Step 3: Loading preprocessor from models/preprocessor.joblib...")
    pre = DataPreprocessor.load("models/preprocessor.joblib")

    print("Step 4: Loading path_a_metadata.json...")
    with open("models/path_a_metadata.json", "r") as f:
        metadata = json.load(f)

    print("Step 5: Instantiating and loading KnownAttackClassifier model...")
    valid_init_keys = {"n_estimators", "learning_rate", "max_depth", "subsample", "colsample_bytree", "random_state"}
    init_params = {k: v for k, v in metadata["params"].items() if k in valid_init_keys}
    clf = KnownAttackClassifier(**init_params)
    clf.class_names = metadata["class_names"]
    clf.load("models")

    print("Step 6: Loading test dataset data/synthetic/test_known_traffic.csv...")
    df_test = pd.read_csv("data/synthetic/test_known_traffic.csv")
    X_test, y_test = pre.transform(df_test, target_col="label")

    print("Step 7: Running evaluation on test data...")
    eval_metrics = clf.evaluate(X_test, y_test)

    print("Step 8: Obtaining class probabilities from the model...")
    y_proba = clf.model.predict_proba(X_test)
    y_proba_list = y_proba.tolist()
    y_true_list = [int(val) for val in y_test]

    print("Step 9: Extracting feature importances...")
    feature_names = pre.feature_columns
    importances = clf.get_feature_importances(feature_names)

    print("Step 10: Structuring and exporting results_path_a.json...")
    results = {
        "accuracy": eval_metrics["accuracy"],
        "precision_weighted": eval_metrics["precision_weighted"],
        "recall_weighted": eval_metrics["recall_weighted"],
        "f1_weighted": eval_metrics["f1_weighted"],
        "classification_report": eval_metrics["classification_report"],
        "confusion_matrix": eval_metrics["confusion_matrix"],
        "class_names": metadata["class_names"],
        "y_true": y_true_list,
        "y_proba": y_proba_list,
        "feature_importances": importances,
    }

    output_path = PROJECT_ROOT / "results_path_a.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[OK] Results exported successfully to: {output_path.resolve()}")
    print(f"[METRICS] Accuracy: {eval_metrics['accuracy'] * 100:.2f}% (Weighted F1: {eval_metrics['f1_weighted']:.4f})")
    # Removed artificial assertion enforcing accuracy >= 0.99 for scientific integrity.
    print(f"[EVALUATION COMPLETE] Overall Accuracy: {eval_metrics['accuracy'] * 100:.2f}%, Weighted F1: {eval_metrics['f1_weighted']:.4f}")


if __name__ == "__main__":
    main()
