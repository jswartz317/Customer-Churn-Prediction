import os
import numpy as np
import pandas as pd


def to_percentile_rank(probs):
    ranks = pd.Series(probs).rank(pct=True)
    return ranks.to_numpy()


def verify_submission(sub_df, test_raw):
    assert len(sub_df) == len(test_raw), "Row count does not match test.csv"
    assert list(sub_df.columns) == ["CustomerID", "Churn"], "Columns must be CustomerID and Churn"
    assert (sub_df["CustomerID"].to_numpy() == test_raw["CustomerID"].to_numpy()).all(), (
        "CustomerID order does not match test.csv"
    )
    churn_vals = sub_df["Churn"].to_numpy()
    assert not pd.isna(churn_vals).any(), "Found NaN values in Churn"
    assert np.isfinite(churn_vals).all(), "Found infinite values in Churn"


def save_submission(test_ids, test_preds, test_raw, out_path):
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    sub_df = pd.DataFrame({
        "CustomerID": test_ids,
        "Churn": test_preds,
    })
    verify_submission(sub_df, test_raw)
    sub_df.to_csv(out_path, index=False)
    return sub_df
