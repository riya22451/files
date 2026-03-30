"""
classical_models.py
--------------------
Classical baseline IDS models (Section 2.1 of the paper):
  - Support Vector Machine  (SVM)
  - Random Forest           (RF)
  - Multi-layer Perceptron  (MLP / Neural Network)

All follow the same fit / predict / evaluate interface so they can be
compared directly against the quantum models.
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)


# ── Shared evaluation helper ──────────────────────────────────────────────────

def evaluate(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "") -> dict:
    """Compute and print classification metrics."""
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)

    if model_name:
        print(f"\n{'─'*50}")
        print(f"  Model  : {model_name}")
        print(f"  Acc    : {acc:.4f}")
        print(f"  Prec   : {prec:.4f}")
        print(f"  Recall : {rec:.4f}")
        print(f"  F1     : {f1:.4f}")
        print(f"  CM     :\n{cm}")
        print(f"{'─'*50}")

    return {"accuracy": acc, "precision": prec, "recall": rec,
            "f1": f1, "confusion_matrix": cm}


# ── SVM ───────────────────────────────────────────────────────────────────────

class ClassicalSVM:
    """
    SVM with RBF kernel – strong baseline for high-dimensional data.
    Paper reference: Table 1, Waghmode et al. (2025), NSL-KDD, 92.1 F1.
    """
    def __init__(self, C: float = 1.0, kernel: str = "rbf"):
        self.model = SVC(C=C, kernel=kernel, probability=False, random_state=42)
        self.name  = f"Classical SVM (kernel={kernel})"

    def fit(self, X: np.ndarray, y: np.ndarray):
        print(f"  Training {self.name} …")
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_pred = self.predict(X)
        return evaluate(y, y_pred, self.name)


# ── Random Forest ─────────────────────────────────────────────────────────────

class ClassicalRandomForest:
    """
    Random Forest – robust ensemble baseline.
    Paper reference: Section 2.1, noted for ensemble robustness.
    """
    def __init__(self, n_estimators: int = 100):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, n_jobs=-1, random_state=42
        )
        self.name = f"Classical Random Forest (n={n_estimators})"

    def fit(self, X: np.ndarray, y: np.ndarray):
        print(f"  Training {self.name} …")
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_pred = self.predict(X)
        return evaluate(y, y_pred, self.name)


# ── MLP Neural Network ────────────────────────────────────────────────────────

class ClassicalMLP:
    """
    Multi-layer Perceptron – deep-learning baseline.
    Paper reference: Table 1, Arnob et al. (2025), 94-98% accuracy.
    """
    def __init__(self, hidden_layer_sizes: tuple = (64, 32), max_iter: int = 200):
        self.model = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            solver="adam",
            max_iter=max_iter,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
        )
        self.name = f"Classical MLP {hidden_layer_sizes}"

    def fit(self, X: np.ndarray, y: np.ndarray):
        print(f"  Training {self.name} …")
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_pred = self.predict(X)
        return evaluate(y, y_pred, self.name)
