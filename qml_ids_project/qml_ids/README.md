# QML-IDS: Quantum-Classical Hybrid Intrusion Detection System

**Implementation of the paper:**
> *"The Quantum-Classical Frontier in Intrusion Detection: A Review"*
> Dr. Rachna Jain et al., JSS Academy of Technical Education, Noida

---

## 📁 Project Structure

```
qml_ids/
├── data_loader.py        # Downloads & preprocesses NSL-KDD dataset
├── classical_models.py   # SVM, Random Forest, MLP baselines
├── quantum_models.py     # QSVM, VQC, Hybrid QNN (PennyLane)
├── visualize.py          # All plots and charts
├── main.py               # Full pipeline (with NSL-KDD download)
├── demo.py               # Quick demo using synthetic data (no download)
├── requirements.txt      # All dependencies
├── data/                 # Auto-created; NSL-KDD files cached here
└── results/              # Auto-created; plots & JSON results saved here
```

---

## ⚙️ Step-by-Step Setup

### Step 1 — Create a virtual environment (recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> ⏱ This takes ~3-5 minutes. PennyLane + PyTorch are the heavy packages.

### Step 3 — Verify installation

```bash
python -c "import pennylane; import torch; print('OK')"
```

---

## 🚀 Running the Project

### Option A — Quick Demo (Synthetic Data, No Download, ~5 min)

Best for first-time testing. Uses generated data, no internet needed.

```bash
python demo.py
```

---

### Option B — Full Pipeline on NSL-KDD Dataset

Downloads the real NSL-KDD dataset (~3 MB) automatically.

```bash
# Fast mode: Classical + VQC + QNN (~10-15 min)
python main.py --mode fast --n_samples 1000 --n_epochs 15

# Full mode: includes QSVM (~30-60 min)
python main.py --mode full --n_samples 1000 --n_epochs 20

# Classical baselines only (< 1 min)
python main.py --mode classical
```

**All available arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--mode` | `fast` | `fast` / `full` / `classical` |
| `--n_samples` | 2000 | Training set size |
| `--n_qubits` | 8 | Qubits = PCA components |
| `--n_epochs` | 20 | Training epochs for VQC/QNN |
| `--test_size` | 500 | Test set size |

> 💡 **Tip:** Start with `--n_samples 500 --n_epochs 10` for a fast first run.

---

## 📊 Output Files (saved to `results/`)

| File | Description |
|------|-------------|
| `model_comparison.png` | Accuracy & F1 bar chart for all models |
| `confusion_matrices.png` | Confusion matrix for each model |
| `loss_curves.png` | Training loss over epochs (VQC, QNN) |
| `pca_variance.png` | PCA explained variance plot |
| `radar_comparison.png` | Radar/spider chart of all metrics |
| `accuracy_trend.png` | QML-IDS accuracy 2022-2025 (Paper Table 4) |
| `results.json` | All numeric results in JSON |

---

## 🔬 Models Implemented

### Classical Baselines (Section 2.1)
| Model | Class | Paper Reference |
|-------|-------|----------------|
| Support Vector Machine | `ClassicalSVM` | Waghmode et al. (2025) — 92.1 F1 |
| Random Forest | `ClassicalRandomForest` | Section 2.1 |
| Neural Network (MLP) | `ClassicalMLP` | Arnob et al. (2025) — 94-98% |

### Quantum Models (Section 3.3)
| Model | Class | Paper Reference |
|-------|-------|----------------|
| Variational Quantum Classifier | `VQC` | Gong et al. (2022) — 97.2% |
| Hybrid QNN | `HybridQNNTrainer` | Kadry et al. (2023) — 98.5% |
| Quantum SVM | `QuantumSVM` | Kim & Madhavi (2024) — 99.87% |

---

## 🧠 Architecture Overview

```
NSL-KDD Raw Data
      │
      ▼
Classical Preprocessing
  • Label encoding (categorical → numeric)
  • MinMax Normalization [0, 1]
      │
      ▼
PCA Reduction → n_qubits components
  (fits quantum hardware qubit budget)
      │
      ├─────────────────────────────────┐
      │                                 │
      ▼                                 ▼
Classical Models                  Quantum Models
  SVM / RF / MLP               VQC / QNN / QSVM
      │                                 │
      └──────────────┬──────────────────┘
                     ▼
              Binary Output
           Normal (0) / Attack (1)
```

---

## 🛠️ Troubleshooting

**Problem:** `ModuleNotFoundError: No module named 'pennylane'`
```bash
pip install pennylane --upgrade
```

**Problem:** Training is very slow
```bash
# Reduce dataset size and epochs
python main.py --n_samples 300 --n_epochs 5 --n_qubits 4
```

**Problem:** Memory error during QSVM
```bash
# QSVM builds an N×N kernel matrix — use fewer samples
python main.py --mode full --n_samples 100
```

**Problem:** `requests.exceptions.ConnectionError` (data download fails)
```bash
# Use demo.py instead (no download needed)
python demo.py
```

---

## 📚 Key Paper Concepts Implemented

| Paper Concept | Code Location |
|---------------|---------------|
| PCA for qubit budget reduction (§5.1) | `data_loader.py → preprocess()` |
| Angle embedding for quantum encoding (§5.1) | `quantum_models.py → VQC._build()` |
| Strongly Entangling Layers ansatz (§3.3) | `quantum_models.py → VQC._build()` |
| Hybrid classical pre-processing + quantum (§4.3) | `quantum_models.py → HybridQNN` |
| Quantum kernel for QSVM (§3.3) | `quantum_models.py → QuantumSVM` |
| Adam optimizer for VQC (§5.1 step 4) | `quantum_models.py → VQC.fit()` |
| NSL-KDD benchmark dataset (§4.1) | `data_loader.py` |

---

## 📦 Dependencies

```
pennylane   ≥0.36    Quantum circuits (replaces Qiskit for simplicity)
torch       ≥2.0     PyTorch for hybrid QNN
scikit-learn≥1.3     Classical ML models and preprocessing
numpy       ≥1.24    Numerical operations
pandas      ≥2.0     Data loading
matplotlib  ≥3.7     Plotting
seaborn     ≥0.12    Plot styling
```
