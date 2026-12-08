"""Utility helpers for model training and evaluation."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

SEED = 123
TARGET_COL = "Churn"
ID_COL = "CustomerID"

def split_data(
    df: pd.DataFrame,
    val_size: float = 0.30,
    seed: int = SEED,
):
    """Split training dataframe into 70% train and 30% validation sets."""
    drop_cols = [col for col in [TARGET_COL, ID_COL] if col in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[TARGET_COL].astype(int)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=val_size,
        random_state=seed,
        stratify=y,
    )
    return X_train, X_val, y_train, y_val

def plot_roc_curve(y_true, y_score, label: str) -> float:
    """Plot a single ROC curve and return the ROC AUC score."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    plt.figure()
    plt.plot(fpr, tpr, label=f"{label} (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Random (AUC = 0.5000)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {label}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()
    return auc

def plot_multiple_roc_curves(y_true, scores_by_label: dict[str, object]) -> dict[str, float]:
    """Plot ROC curves for multiple models on a single figure and return AUCs."""
    aucs: dict[str, float] = {}

    plt.figure(figsize=(8, 6))
    for label, y_score in scores_by_label.items():
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = roc_auc_score(y_true, y_score)
        aucs[label] = auc
        plt.plot(fpr, tpr, label=f"{label} (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Random (AUC = 0.5000)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Validation ROC Curves - Model Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()
    return aucs

if __name__ == "__main__":
    from src.data.load_data import load_dataset
    from src.data.preprocess import clean_dataset
    raw = load_dataset("data/raw/train.csv")
    clean = clean_dataset(raw)
    X_train, X_val, y_train, y_val = split_data(clean)
    print("Train size:", X_train.shape)
    print("Validation size:", X_val.shape)
