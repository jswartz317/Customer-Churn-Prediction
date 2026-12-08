"""Exploratory data analysis helpers for customer churn data."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

def plot_eda(df: pd.DataFrame, target_col: str = "Churn", output_dir: str = "outputs") -> None:
    """Print basic summary stats and save simple EDA charts."""
    print("\n--- EDA Summary ---")
    print("Columns and data types:")
    print(df.dtypes)
    print("\nMissing values per column:")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    if target_col in df.columns:
        print(f"\nTarget ({target_col}) distribution:")
        print(df[target_col].value_counts(dropna=False))

        plt.figure(figsize=(6, 4))
        sns.countplot(x=df[target_col])
        plt.title(f"{target_col} Class Counts")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/eda_target_counts.png")
        plt.close()

    num_cols = df.select_dtypes(include="number").columns.tolist()
    num_cols = [c for c in num_cols if c != target_col]
    if num_cols:
        col_to_plot = num_cols[0]
        plt.figure(figsize=(7, 4))
        sns.histplot(data=df, x=col_to_plot, hue=target_col if target_col in df.columns else None, bins=25, kde=False)
        plt.title(f"Distribution of {col_to_plot}")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/eda_{col_to_plot}_hist.png")
        plt.close()
