import time
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from src.data.load_data import load_dataset
from src.data.preprocess import clean_dataset, prepare_feature_tables
from src.features.build_features import add_domain_features

start_time = time.time()
train_raw = load_dataset("data/raw/train.csv")
test_raw = load_dataset("data/raw/test.csv")
X_full_raw, y_full, X_test_raw, test_ids = prepare_feature_tables(train_raw, test_raw)
X_full_fe = add_domain_features(X_full_raw)
X_test_fe = add_domain_features(X_test_raw)
X_tr_raw, X_va_raw, y_tr, y_va = train_test_split(
    X_full_fe,
    y_full,
    test_size=0.20,
    stratify=y_full,
    random_state=123,
)
X_tr, X_va, X_te = clean_dataset(X_tr_raw, X_va_raw, X_test_fe)
knn = KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=-1)
knn.fit(X_tr, y_tr)
va_probs = knn.predict_proba(X_va)[:, 1]
auc_score = roc_auc_score(y_va, va_probs)
elapsed = time.time() - start_time
print("k-NN ROC AUC:", round(float(auc_score), 4))
print("Elapsed seconds:", round(elapsed, 1))
