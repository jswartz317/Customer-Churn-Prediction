import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score

train_raw = pd.read_csv("data/raw/train.csv")
y = train_raw["Churn"].astype(int).to_numpy()
calls = pd.to_numeric(train_raw["Support Calls"], errors="coerce").fillna(0.0).to_numpy()
dummy = DummyClassifier(strategy="prior")
dummy.fit(np.zeros((len(y), 1)), y)
dummy_probs = dummy.predict_proba(np.zeros((len(y), 1)))[:, 1]

print("Dummy ROC AUC:", round(float(roc_auc_score(y, dummy_probs)), 4))
print("Support Calls alone ROC AUC:", round(float(roc_auc_score(y, calls)), 4))
