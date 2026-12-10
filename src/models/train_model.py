import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data.preprocess import clean_dataset

def to_percentile_rank(probs):
    ranks = pd.Series(probs).rank(pct=True)
    return ranks.to_numpy()

def blend_rank_predictions(hgb_preds, rf_preds, et_preds):
    hgb_rank = to_percentile_rank(hgb_preds)
    rf_rank = to_percentile_rank(rf_preds)
    et_rank = to_percentile_rank(et_preds)
    blended = 0.50 * hgb_rank + 0.30 * rf_rank + 0.20 * et_rank
    return blended

def run_5fold_training(X_full_raw, y_full, X_test_raw, n_splits=5, seed=123):
    y_arr = y_full.to_numpy()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_hgb = np.zeros(len(X_full_raw))
    oof_rf = np.zeros(len(X_full_raw))
    oof_et = np.zeros(len(X_full_raw))
    test_hgb_ranks = np.zeros(len(X_test_raw))
    test_rf_ranks = np.zeros(len(X_test_raw))
    test_et_ranks = np.zeros(len(X_test_raw))
    fold_num = 1
    for tr_idx, va_idx in skf.split(X_full_raw, y_arr):
        X_tr_part = X_full_raw.iloc[tr_idx]
        X_va_part = X_full_raw.iloc[va_idx]
        y_tr = y_arr[tr_idx]
        y_va = y_arr[va_idx]
        X_tr, X_va, X_te = clean_dataset(X_tr_part, X_va_part, X_test_raw)
        hgb = HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.03,
            max_leaf_nodes=31,
            min_samples_leaf=50,
            l2_regularization=1.0,
            random_state=seed + fold_num,
        )
        hgb.fit(X_tr, y_tr)
        va_hgb = hgb.predict_proba(X_va)[:, 1]
        te_hgb = hgb.predict_proba(X_te)[:, 1]
        oof_hgb[va_idx] = va_hgb
        test_hgb_ranks = test_hgb_ranks + to_percentile_rank(te_hgb) / n_splits
        rf = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=10,
            random_state=seed + fold_num,
            n_jobs=-1,
        )
        rf.fit(X_tr, y_tr)
        va_rf = rf.predict_proba(X_va)[:, 1]
        te_rf = rf.predict_proba(X_te)[:, 1]
        oof_rf[va_idx] = va_rf
        test_rf_ranks = test_rf_ranks + to_percentile_rank(te_rf) / n_splits
        et = ExtraTreesClassifier(
            n_estimators=200,
            min_samples_leaf=10,
            random_state=seed + fold_num,
            n_jobs=-1,
        )
        et.fit(X_tr, y_tr)
        va_et = et.predict_proba(X_va)[:, 1]
        te_et = et.predict_proba(X_te)[:, 1]
        oof_et[va_idx] = va_et
        test_et_ranks = test_et_ranks + to_percentile_rank(te_et) / n_splits
        fold_auc = roc_auc_score(y_va, va_hgb)
        print("Fold", fold_num, "HistGB ROC AUC:", round(fold_auc, 4))
        fold_num = fold_num + 1
    oof_blend = blend_rank_predictions(oof_hgb, oof_rf, oof_et)
    scores = {
        "HistGB": float(roc_auc_score(y_arr, oof_hgb)),
        "RandomForest": float(roc_auc_score(y_arr, oof_rf)),
        "ExtraTrees": float(roc_auc_score(y_arr, oof_et)),
        "RankBlend": float(roc_auc_score(y_arr, oof_blend)),
    }

    final_test_preds = 0.50 * test_hgb_ranks + 0.30 * test_rf_ranks + 0.20 * test_et_ranks
    return final_test_preds, scores
