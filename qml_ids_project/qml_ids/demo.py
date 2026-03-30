"""
demo.py
--------
Self-contained demo that generates synthetic data (no internet needed)
and runs the full pipeline. Useful for quick testing.

Usage:
    python demo.py
"""

import numpy as np
import time
import os

# ── Generate synthetic intrusion data (mimics NSL-KDD binary classification) ─
np.random.seed(42)
N_TRAIN, N_TEST, N_FEATURES = 800, 200, 8

print("Generating synthetic IDS dataset (normal vs attack traffic)…")
# Normal traffic: centred near 0.3
X_normal_tr = np.random.randn(N_TRAIN // 2, N_FEATURES) * 0.15 + 0.3
X_attack_tr = np.random.randn(N_TRAIN // 2, N_FEATURES) * 0.20 + 0.7

X_normal_te = np.random.randn(N_TEST // 2, N_FEATURES) * 0.15 + 0.3
X_attack_te = np.random.randn(N_TEST // 2, N_FEATURES) * 0.20 + 0.7

X_train = np.vstack([X_normal_tr, X_attack_tr]).astype(np.float32)
y_train = np.array([0]*(N_TRAIN//2) + [1]*(N_TRAIN//2))

X_test  = np.vstack([X_normal_te, X_attack_te]).astype(np.float32)
y_test  = np.array([0]*(N_TEST//2) + [1]*(N_TEST//2))

# Clip to [0, π] (angle embedding range)
X_train = np.clip(X_train, 0, np.pi)
X_test  = np.clip(X_test,  0, np.pi)

# ── Shuffle ───────────────────────────────────────────────────────────────────
idx = np.random.permutation(N_TRAIN); X_train, y_train = X_train[idx], y_train[idx]
idx = np.random.permutation(N_TEST);  X_test,  y_test  = X_test[idx],  y_test[idx]

print(f"  Train: {X_train.shape}  Test: {X_test.shape}")

# ── Classical models ──────────────────────────────────────────────────────────
from classical_models import ClassicalSVM, ClassicalRandomForest, ClassicalMLP

results   = {}
loss_dict = {}

print("\n── Classical SVM ──")
svm = ClassicalSVM()
svm.fit(X_train, y_train)
results["Classical SVM"] = svm.evaluate(X_test, y_test)

print("\n── Random Forest ──")
rf = ClassicalRandomForest()
rf.fit(X_train, y_train)
results["Classical RF"] = rf.evaluate(X_test, y_test)

print("\n── Classical MLP ──")
mlp = ClassicalMLP()
mlp.fit(X_train, y_train)
results["Classical MLP"] = mlp.evaluate(X_test, y_test)

# ── VQC ───────────────────────────────────────────────────────────────────────
from quantum_models import VQC

print("\n── Variational Quantum Classifier (VQC) ──")
vqc = VQC(n_qubits=8, n_layers=2, n_epochs=15, batch_size=32, lr=0.01)
vqc.fit(X_train, y_train)
results["VQC"] = vqc.evaluate(X_test, y_test)
loss_dict["VQC"] = vqc.losses

# ── Hybrid QNN ────────────────────────────────────────────────────────────────
from quantum_models import HybridQNNTrainer

print("\n── Hybrid QNN ──")
qnn = HybridQNNTrainer(n_features=8, n_qubits=8, n_layers=2,
                       n_epochs=15, batch_size=64, lr=1e-3)
qnn.fit(X_train, y_train)
results["Hybrid QNN"] = qnn.evaluate(X_test, y_test)
loss_dict["Hybrid QNN"] = qnn.losses

# ── Plots ─────────────────────────────────────────────────────────────────────
from visualize import (
    plot_comparison, plot_confusion_matrices,
    plot_loss_curves, plot_radar, plot_accuracy_trend
)

print("\n── Generating plots ──")
plot_comparison(results, title="Demo IDS Model Comparison")
plot_confusion_matrices(results)
plot_loss_curves(loss_dict)
plot_radar(results)
plot_accuracy_trend()

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "═"*55)
print("  RESULTS SUMMARY")
print("═"*55)
print(f"{'Model':<20} {'Accuracy':>10} {'F1':>10}")
print("─"*42)
for model, res in results.items():
    print(f"{model:<20} {res['accuracy']:>10.4f} {res['f1']:>10.4f}")

print(f"\n✅  Plots saved to: {os.path.abspath('results/')}\n")
