"""
main.py
--------
Entry point for the QML-based IDS project.

Usage:
    python main.py --mode fast      # Classical + VQC only (< 5 min)
    python main.py --mode full      # All models including QSVM (slower)
    python main.py --mode classical # Classical baselines only
    python main.py --n_samples 1000 # Limit dataset size for quicker runs
    python main.py --n_qubits 4     # Reduce qubit count for speed

Implements the hybrid pipeline from Section 5.1 of the paper:
  Data → PCA → Quantum Encoding → VQC/QSVM/QNN → Output
"""

import argparse
import time
import numpy as np
import json
import os

from data_loader     import preprocess
from classical_models import ClassicalSVM, ClassicalRandomForest, ClassicalMLP
from quantum_models  import VQC, HybridQNNTrainer, QuantumSVM
from visualize       import (
    plot_comparison, plot_confusion_matrices,
    plot_loss_curves, plot_pca_variance,
    plot_radar, plot_accuracy_trend
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser(description="QML-IDS: Quantum Machine Learning Intrusion Detection")
    p.add_argument("--mode",      default="fast",
                   choices=["fast", "full", "classical"],
                   help="Which models to run (default: fast)")
    p.add_argument("--n_samples", type=int, default=2000,
                   help="Max training samples (default: 2000)")
    p.add_argument("--n_qubits",  type=int, default=8,
                   help="Number of qubits / PCA components (default: 8)")
    p.add_argument("--n_epochs",  type=int, default=20,
                   help="Epochs for VQC / QNN training (default: 20)")
    p.add_argument("--test_size", type=int, default=500,
                   help="Test set size (default: 500)")
    return p.parse_args()


def subsample(X, y, n):
    """Balanced subsample of n examples."""
    if len(X) <= n:
        return X, y
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    half = n // 2
    idx0 = np.random.choice(idx0, min(half, len(idx0)), replace=False)
    idx1 = np.random.choice(idx1, min(half, len(idx1)), replace=False)
    idx  = np.concatenate([idx0, idx1])
    np.random.shuffle(idx)
    return X[idx], y[idx]


def banner(text):
    width = 60
    print("\n" + "═" * width)
    print(f"  {text}")
    print("═" * width)


def main():
    args = parse_args()
    np.random.seed(42)

    banner("QML-IDS  |  Quantum-Classical Hybrid Intrusion Detection")
    print(f"  Mode      : {args.mode}")
    print(f"  n_qubits  : {args.n_qubits}")
    print(f"  n_samples : {args.n_samples}")
    print(f"  n_epochs  : {args.n_epochs}")

    # ── 1. Data loading & preprocessing ──────────────────────────────────────
    banner("Step 1 – Data Loading & PCA Preprocessing")
    data = preprocess(n_components=args.n_qubits)

    X_train, y_train = subsample(data["X_train"], data["y_train"], args.n_samples)
    X_test,  y_test  = subsample(data["X_test"],  data["y_test"],  args.test_size)

    print(f"  Using {len(X_train)} train / {len(X_test)} test samples")

    # Visualise PCA
    plot_pca_variance(data["pca"], len(data["feature_names"]))
    plot_accuracy_trend()

    # ── 2. Train & evaluate models ────────────────────────────────────────────
    results   = {}
    loss_dict = {}
    timings   = {}

    # ── Classical models ──────────────────────────────────────────────────────
    banner("Step 2 – Classical Baselines")

    for clf in [
        ClassicalSVM(),
        ClassicalRandomForest(),
        ClassicalMLP(),
    ]:
        t0 = time.time()
        clf.fit(X_train, y_train)
        metrics = clf.evaluate(X_test, y_test)
        timings[clf.name] = round(time.time() - t0, 2)
        # Normalise name for results dict
        short = clf.name.split(" (")[0]  # e.g. "Classical SVM"
        results[short] = metrics

    if args.mode == "classical":
        print("\n  [mode=classical] Skipping quantum models.")
    else:
        # ── VQC ───────────────────────────────────────────────────────────────
        banner("Step 3 – Variational Quantum Classifier (VQC)")
        vqc = VQC(
            n_qubits   = args.n_qubits,
            n_layers   = 2,
            n_epochs   = args.n_epochs,
            batch_size = 32,
            lr         = 0.01,
        )
        t0 = time.time()
        vqc.fit(X_train, y_train)
        results["VQC"] = vqc.evaluate(X_test, y_test)
        timings["VQC"] = round(time.time() - t0, 2)
        loss_dict["VQC"] = vqc.losses

        # ── Hybrid QNN ────────────────────────────────────────────────────────
        banner("Step 4 – Hybrid Quantum Neural Network (QNN)")
        qnn = HybridQNNTrainer(
            n_features = args.n_qubits,
            n_qubits   = args.n_qubits,
            n_layers   = 2,
            n_epochs   = args.n_epochs,
            batch_size = 64,
            lr         = 1e-3,
        )
        t0 = time.time()
        qnn.fit(X_train, y_train)
        results["Hybrid QNN"] = qnn.evaluate(X_test, y_test)
        timings["Hybrid QNN"] = round(time.time() - t0, 2)
        loss_dict["Hybrid QNN"] = qnn.losses

        # ── QSVM (only in full mode – slow for large datasets) ─────────────
        if args.mode == "full":
            banner("Step 5 – Quantum SVM (QSVM)")
            # QSVM is O(N²) in kernel evaluations – keep small
            qsvm_train = min(200, len(X_train))
            qsvm_test  = min(100, len(X_test))
            print(f"  Using {qsvm_train} train / {qsvm_test} test samples for QSVM")
            Xq_tr, yq_tr = subsample(X_train, y_train, qsvm_train)
            Xq_te, yq_te = subsample(X_test,  y_test,  qsvm_test)
            qsvm = QuantumSVM(n_qubits=args.n_qubits)
            t0 = time.time()
            qsvm.fit(Xq_tr, yq_tr)
            results["Quantum SVM"] = qsvm.evaluate(Xq_te, yq_te)
            timings["Quantum SVM"] = round(time.time() - t0, 2)

    # ── 3. Visualisations ─────────────────────────────────────────────────────
    banner("Step 5 – Generating Visualisations")
    plot_comparison(results)
    plot_confusion_matrices(results)
    plot_radar(results)
    if loss_dict:
        plot_loss_curves(loss_dict)

    # ── 4. Summary table ──────────────────────────────────────────────────────
    banner("Final Results Summary")
    header = f"{'Model':<28} {'Acc':>7} {'Prec':>7} {'Recall':>7} {'F1':>7} {'Time(s)':>9}"
    print(header)
    print("─" * len(header))
    for model, res in results.items():
        t = timings.get(model, timings.get(model.split("(")[0].strip(), "–"))
        print(
            f"{model:<28} "
            f"{res['accuracy']:>7.4f} "
            f"{res['precision']:>7.4f} "
            f"{res['recall']:>7.4f} "
            f"{res['f1']:>7.4f} "
            f"{str(t):>9}"
        )

    # Save JSON results
    json_results = {}
    for m, r in results.items():
        json_results[m] = {
            k: (v.tolist() if hasattr(v, "tolist") else v)
            for k, v in r.items()
        }
    json_path = os.path.join(RESULTS_DIR, "results.json")
    with open(json_path, "w") as f:
        json.dump(json_results, f, indent=2)
    print(f"\n  Results saved to {json_path}")
    print(f"  Plots saved to   {RESULTS_DIR}/")
    print("\n✅  Done!\n")


if __name__ == "__main__":
    main()
