import numpy as np

class SimpleRuleProbabilityModel:
    """Rule-based baseline that outputs continuous probabilities in [0, 1]."""

    def __init__(self, base_rate: float):
        self.base_rate = float(np.clip(base_rate, 0.05, 0.95))

    def predict_proba(self, X) -> np.ndarray:
        n = len(X)
        p1 = np.full(n, self.base_rate, dtype=float)
        if hasattr(X, "shape") and X.shape[1] > 0:
            col = np.asarray(X.iloc[:, 0] if hasattr(X, "iloc") else X[:, 0], dtype=float)
            std = np.std(col)
            if std > 0:
                z = np.clip((col - np.mean(col)) / std, -2.0, 2.0)
                p1 = np.clip(self.base_rate + 0.10 * z, 0.01, 0.99)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

def train_dumb_model(X_train, y_train):
    return SimpleRuleProbabilityModel(base_rate=float(np.mean(y_train)))
