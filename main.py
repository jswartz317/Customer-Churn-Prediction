import random
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.data.load_data import load_dataset
from src.data.preprocess import clean_dataset
from src.models.dt_model import train_dt_model
from src.models.dumb_model import train_dumb_model
from src.models.knn_model import train_knn_model
from src.models.train_model import split_data
from src.visualization.eda import plot_eda
from src.visualization.performance import (
    plot_confusion_matrices,
    plot_performance_comparison,
)

SEED = 123
ID_COL = "CustomerID"
TARGET_COL = "Churn"


def print_validation_metrics(name: str, y_val, y_prob, threshold: float = 0.5) -> None:
    """Print ROC AUC, accuracy, precision, recall, specificity, F1, and confusion matrix."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_val, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    print(f"\n--- {name} (Validation) ---")
    print(f"ROC AUC:     {roc_auc_score(y_val, y_prob):.4f}")
    print(f"Accuracy:    {accuracy_score(y_val, y_pred):.4f}")
    print(f"Precision:   {precision_score(y_val, y_pred, zero_division=0):.4f}")
    print(f"Recall:      {recall_score(y_val, y_pred, zero_division=0):.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1 Score:    {f1_score(y_val, y_pred, zero_division=0):.4f}")
    print("Confusion Matrix:")
    print(cm)


def plot_all_validation_rocs(y_val, prob_dict: dict, out_path: str = "outputs/val_roc_curves.png") -> None:
    """Plot ROC curves for all 3 models on a single figure with AUC values."""
    plt.figure(figsize=(8, 6))
    for label, probs in prob_dict.items():
        fpr, tpr, _ = roc_curve(y_val, probs)
        auc = roc_auc_score(y_val, probs)
        plt.plot(fpr, tpr, label=f"{label} (AUC = {auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random Guess (AUC = 0.5000)")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("Validation ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.show()


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)

    print("---Loading train and test data...")
    train_raw = load_dataset("data/raw/train.csv")
    test_raw = load_dataset("data/raw/test.csv")
    print(f"Raw train shape: {train_raw.shape} | Raw test shape: {test_raw.shape}")

    print("---Cleaning and encoding data...")
    # clean_dataset should return cleaned X_train_ready, X_val_ready, X_test_ready (or clean_df)
    X_train_full = train_raw.drop(columns=[TARGET_COL, ID_COL], errors="ignore")
    y_full = train_raw[TARGET_COL].astype(int)
    X_test_ids = test_raw[ID_COL]
    X_test_raw = test_raw.drop(columns=[ID_COL], errors="ignore")

    print("---Splitting 70% train / 30% validation...")
    X_train_split, X_val_split, y_train, y_val = split_data(
        X_train_full, y_full, test_size=0.30, seed=SEED
    )

    print("---Creating EDA visuals...")
    plot_eda(train_raw)

    # Fit cleaning/encoding/scaling only on X_train_split to avoid leakage
    X_train, X_val, X_test = clean_dataset(X_train_split, X_val_split, X_test_raw)

    print("---Training models...")
    dumb_model = train_dumb_model(X_train, y_train)
    knn_model, best_k = train_knn_model(X_train, y_train, X_val, y_val, k_values=[3, 5, 9, 15, 21])
    dt_model = train_dt_model(X_train, y_train, max_depth=5, seed=SEED)

    print("---Evaluating all 3 models on the same validation set...")
    val_prob_dumb = dumb_model.predict_proba(X_val)[:, 1]
    val_prob_knn = knn_model.predict_proba(X_val)[:, 1]
    val_prob_dt = dt_model.predict_proba(X_val)[:, 1]

    print_validation_metrics("Rule Baseline", y_val, val_prob_dumb)
    print_validation_metrics(f"k-NN (k={best_k})", y_val, val_prob_knn)
    print_validation_metrics("Decision Tree", y_val, val_prob_dt)

    # Plot all 3 confusion matrices and comparison visuals
    plot_confusion_matrices(
        y_val,
        (val_prob_dumb >= 0.5).astype(int),
        (val_prob_knn >= 0.5).astype(int),
        (val_prob_dt >= 0.5).astype(int),
    )
    plot_performance_comparison(
        y_val,
        (val_prob_dumb >= 0.5).astype(int),
        (val_prob_knn >= 0.5).astype(int),
        (val_prob_dt >= 0.5).astype(int),
    )

    # Plot all 3 ROC curves together on one plot
    prob_map = {
        "Rule Baseline": val_prob_dumb,
        f"k-NN (k={best_k})": val_prob_knn,
        "Decision Tree": val_prob_dt,
    }
    plot_all_validation_rocs(y_val, prob_map)

    # Pick highest validation ROC AUC model for test submission
    aucs = {name: roc_auc_score(y_val, probs) for name, probs in prob_map.items()}
    best_name = max(aucs, key=aucs.get)
    print(f"\nBest validation model: {best_name} (ROC AUC = {aucs[best_name]:.4f})")

    model_lookup = {
        "Rule Baseline": dumb_model,
        f"k-NN (k={best_k})": knn_model,
        "Decision Tree": dt_model,
    }
    best_model = model_lookup[best_name]

    print(f"---Generating test predictions with {best_name}...")
    test_probs = best_model.predict_proba(X_test)[:, 1]
    submission = pd.DataFrame({
        ID_COL: X_test_ids,
        TARGET_COL: test_probs,
    })
    submission.to_csv("outputs/submission.csv", index=False)
    print("Saved outputs/submission.csv")
    print("Done.")


if __name__ == "__main__":
    main()
