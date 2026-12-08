from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

def train_knn_model(X_train, y_train, X_val, y_val, k_values=(3, 5, 9, 15, 21)):
    """Find k with best validation ROC AUC and return (best_model, best_k)."""
    best_k = k_values[0]
    best_auc = -1.0
    best_model = None
    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        val_probs = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, val_probs)
        print(f"  k-NN k={k} -> Val ROC AUC: {auc:.4f}")
        if auc > best_auc:
            best_auc = auc
            best_k = k
            best_model = model
    return best_model, best_k
