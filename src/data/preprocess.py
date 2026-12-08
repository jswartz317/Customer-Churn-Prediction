"""Functions for cleaning, encoding, and scaling features without data leakage."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.3,
    random_state: int = 42,
):
    """Split features and target into 70% train and 30% validation sets."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

def clean_dataset(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
):
    """Clean missing values, one-hot encode categories, and scale features."""
    n_train = len(X_train)
    n_val = len(X_val)
    combined = pd.concat([X_train, X_val, X_test], ignore_index=True)
    for col in combined.columns:
        if combined[col].dtype == object:
            converted = pd.to_numeric(combined[col], errors="coerce")
            non_null_ratio = converted.notna().mean()
            if non_null_ratio > 0.8:
                combined[col] = converted

    num_cols = combined.select_dtypes(include="number").columns
    cat_cols = combined.select_dtypes(exclude="number").columns

    for col in num_cols:
        train_median = combined.iloc[:n_train][col].median()
        combined[col] = combined[col].fillna(train_median)
    for col in cat_cols:
        combined[col] = combined[col].fillna("Missing").astype(str)

    encoded = pd.get_dummies(combined, columns=cat_cols, drop_first=False)
    X_train_enc = encoded.iloc[:n_train].copy()
    X_val_enc = encoded.iloc[n_train : n_train + n_val].copy()
    X_test_enc = encoded.iloc[n_train + n_val :].copy()
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_enc),
        columns=X_train_enc.columns,
        index=X_train_enc.index,
    )
    X_val_scaled = pd.DataFrame(
        scaler.transform(X_val_enc),
        columns=X_val_enc.columns,
        index=X_val_enc.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_enc),
        columns=X_test_enc.columns,
        index=X_test_enc.index,
    )
    return X_train_scaled, X_val_scaled, X_test_scaled
