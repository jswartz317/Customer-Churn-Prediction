"""Model evaluation metrics and validation visual comparisons."""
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
)

def compute_all_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Calculate ROC AUC, accuracy, precision, recall, specificity, F1, and confusion matrix."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": cm,
    }

def plot_confusion_matrices(
    y_val,
    probs_by_model: dict[str, np.ndarray],
    threshold: float = 0.5,
    output_path: str = "outputs/confusion_matrices.png",
) -> None:
    """Plot confusion matrices side-by-side for all 3 validation models."""
    fig, axes = plt.subplots(1, len(probs_by_model), figsize=(5 * len(probs_by_model), 4))
    if len(probs_by_model) == 1:
        axes = [axes]
    for ax, (name, probs) in zip(axes, probs_by_model.items()):
        preds = (np.asarray(probs) >= threshold).astype(int)
        cm = confusion_matrix(y_val, preds)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_title(f"{name}\nConfusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()

def plot_performance_comparison(
    y_val,
    probs_by_model: dict[str, np.ndarray],
    threshold: float = 0.5,
    output_path: str = "outputs/metrics_comparison.png",
) -> pd.DataFrame:
    """Print and plot accuracy, precision, recall, specificity, and F1 for all models."""
    rows = []
    for name, probs in probs_by_model.items():
        m = compute_all_metrics(y_val, probs, threshold=threshold)
        rows.append(
            {
                "Model": name,
                "ROC AUC": m["roc_auc"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "Specificity": m["specificity"],
                "F1": m["f1"],
            }
        )
        print(f"\n=== {name} ===")
        print(
            f"ROC AUC: {m['roc_auc']:.4f} | Accuracy: {m['accuracy']:.4f} | "
            f"Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f} | "
            f"Specificity: {m['specificity']:.4f} | F1: {m['f1']:.4f}"
        )
        print("Confusion Matrix:\n", m["confusion_matrix"])

    metrics_df = pd.DataFrame(rows)
    melted = metrics_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "Specificity", "F1"],
        var_name="Metric",
        value_name="Score",
    )
    plt.figure(figsize=(9, 5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model")
    plt.ylim(0, 1.05)
    plt.title("Validation Metrics Across Models")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()

    return metrics_df
