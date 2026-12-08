import os
import pandas as pd
from sklearn.metrics import accuracy_score

from src.data.load_data import load_dataset
from src.data.preprocess import clean_dataset
from src.models.dt_model import train_dt_model
from src.models.dumb_model import train_dumb_model
from src.models.knn_model import train_knn_model
from src.models.train_model import split_data

SEED = 123

def main():
    train_df = load_dataset("data/raw/train.csv")
    test_df = load_dataset("data/raw/test.csv")

    X_full = train_df.drop(columns=["Churn", "CustomerID"], errors="ignore")
    y_full = train_df["Churn"].astype(int)
    X_test_raw = test_df.drop(columns=["CustomerID"], errors="ignore")

    X_train_raw, X_val_raw, y_train, y_val = split_data(
        X_full, y_full, test_size=0.30, seed=SEED
    )

    X_train, X_val, X_test = clean_dataset(X_train_raw, X_val_raw, X_test_raw)

    dumb_model = train_dumb_model(X_train, y_train)
    knn_model = train_knn_model(X_train, y_train)
    dt_model = train_dt_model(X_train, y_train)

    for name, model in [("Dumb", dumb_model), ("KNN", knn_model), ("DT", dt_model)]:
        preds = model.predict(X_val)
        print(name, "val accuracy:", accuracy_score(y_val, preds))

    os.makedirs("outputs", exist_ok=True)
    test_preds = dt_model.predict(X_test)
    submission = pd.DataFrame({
        "CustomerID": test_df["CustomerID"],
        "Churn": test_preds,
    })
    submission.to_csv("outputs/submission.csv", index=False)

if __name__ == "__main__":
    main()
