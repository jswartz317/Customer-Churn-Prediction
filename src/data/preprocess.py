import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

DROP_COLUMNS = ["Churn", "CustomerID", "Payment Delay"]


def prepare_feature_tables(train_raw, test_raw):
    y_full = train_raw["Churn"].astype(int)
    test_ids = test_raw["CustomerID"]

    X_full_raw = train_raw.copy()
    X_test_raw = test_raw.copy()

    for col in DROP_COLUMNS:
        if col in X_full_raw.columns:
            X_full_raw = X_full_raw.drop(columns=[col])
        if col in X_test_raw.columns:
            X_test_raw = X_test_raw.drop(columns=[col])

    shared_cols = []
    for col in X_full_raw.columns:
        if col in X_test_raw.columns:
            shared_cols.append(col)

    X_full_raw = X_full_raw[shared_cols]
    X_test_raw = X_test_raw[shared_cols]

    return X_full_raw, y_full, X_test_raw, test_ids


def clean_dataset(X_train_raw, X_val_raw, X_test_raw):
    X_tr = X_train_raw.copy()
    X_va = X_val_raw.copy()
    X_te = X_test_raw.copy()

    for col in X_tr.columns:
        tr_numeric = pd.to_numeric(X_tr[col], errors="coerce")
        non_null_count = tr_numeric.notna().sum()
        total_count = len(tr_numeric)

        if total_count > 0 and (non_null_count / total_count) >= 0.5:
            X_tr[col] = tr_numeric
            X_va[col] = pd.to_numeric(X_va[col], errors="coerce")
            X_te[col] = pd.to_numeric(X_te[col], errors="coerce")
        else:
            tr_cat = X_tr[col].fillna("Missing").astype(str)
            va_cat = X_va[col].fillna("Missing").astype(str)
            te_cat = X_te[col].fillna("Missing").astype(str)

            unique_vals = sorted(tr_cat.unique())
            code_map = {}
            index = 0
            for val in unique_vals:
                code_map[val] = index
                index = index + 1

            X_tr[col] = tr_cat.map(code_map).fillna(-1)
            X_va[col] = va_cat.map(code_map).fillna(-1)
            X_te[col] = te_cat.map(code_map).fillna(-1)

    imputer = SimpleImputer(strategy="median")
    X_tr_imp = imputer.fit_transform(X_tr)
    X_va_imp = imputer.transform(X_va)
    X_te_imp = imputer.transform(X_te)

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_imp)
    X_va_scaled = scaler.transform(X_va_imp)
    X_te_scaled = scaler.transform(X_te_imp)

    X_tr_clean = pd.DataFrame(X_tr_scaled, columns=X_tr.columns, index=X_tr.index)
    X_va_clean = pd.DataFrame(X_va_scaled, columns=X_va.columns, index=X_va.index)
    X_te_clean = pd.DataFrame(X_te_scaled, columns=X_te.columns, index=X_te.index)

    return X_tr_clean, X_va_clean, X_te_clean
