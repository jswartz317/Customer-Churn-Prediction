import os
import numpy as np
import pandas as pd
from src.data.load_data import load_dataset
from src.data.preprocess import prepare_feature_tables
from src.features.build_features import add_domain_features
from src.models.train_model import run_5fold_training

def verify_submission(sub_df, test_raw):
    assert len(sub_df) == len(test_raw), "Row count does not match test.csv"
    assert list(sub_df.columns) == ["CustomerID", "Churn"], "Columns must be CustomerID and Churn"
    assert (sub_df["CustomerID"].to_numpy() == test_raw["CustomerID"].to_numpy()).all(), (
        "CustomerID order does not match test.csv"
    )
    churn_vals = sub_df["Churn"].to_numpy()
    assert not pd.isna(churn_vals).any(), "Found NaN values in Churn"
    assert np.isfinite(churn_vals).all(), "Found infinite values in Churn"

def main():
    train_raw = load_dataset("data/raw/train.csv")
    test_raw = load_dataset("data/raw/test.csv")
    X_full_raw, y_full, X_test_raw, test_ids = prepare_feature_tables(train_raw, test_raw)
    X_full_fe = add_domain_features(X_full_raw)
    X_test_fe = add_domain_features(X_test_raw)
    test_preds, scores = run_5fold_training(
        X_full_fe,
        y_full,
        X_test_fe,
        n_splits=5,
        seed=123,
    )
    print("\n5-Fold Out-of-Fold ROC AUC:")
    for model_name, auc_score in scores.items():
        print(" ", model_name, ":", round(auc_score, 4))
    os.makedirs("outputs", exist_ok=True)
    out_path = os.path.join("outputs", "submission_5fold_fe.csv")
    sub_df = pd.DataFrame({
        "CustomerID": test_ids,
        "Churn": test_preds,
    })
    verify_submission(sub_df, test_raw)
    sub_df.to_csv(out_path, index=False)

    print("\nSaved verified submission to", out_path)
    print("Rows:", len(sub_df), "| Mean Churn:", round(float(sub_df["Churn"].mean()), 4))

if __name__ == "__main__":
    main()
