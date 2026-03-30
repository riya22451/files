"""
quantum_models.py
------------------
Quantum Machine Learning IDS models (Section 3 of the paper):

  1. QuantumSVM  (QSVM)  – quantum kernel via angle embedding
  2. VQC         – Variational Quantum Classifier with trainable ansatz
  3. QNN         – Quantum Neural Network (hybrid)

All run on PennyLane's default.qubit simulator (NISQ-equivalent).
Paper references: Section 3.3, Table 2, Table 3.
"""

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
from classical_models import evaluate


# ────────────────────────────────────────────────────────────────────────────
#  1. Quantum SVM  (QSVM)
#     Paper: Section 3.3, "The QSVM constructs a quantum kernel by applying
#            quantum transformations to encode data into qubit states."
# ────────────────────────────────────────────────────────────────────────────

class QuantumSVM:
    """
    QSVM using angle embedding to build a quantum kernel matrix,
    then fitting a classical SVM on top of it.

    Matches: Kim & Madhavi (2024) - 99.87% on DDoS; 
             Kalinin & Krundyshev (2025) - 98% with QSVM.
    """

    def __init__(self, n_qubits: int = 8):
        self.n_qubits = n_qubits
        self.name = f"Quantum SVM ({n_qubits} qubits)"
        self.device = qml.device("default.qubit", wires=n_qubits)
        self._build_kernel_circuit()
        self.svm = SVC(kernel="precomputed", probability=False)

    def _build_kernel_circuit(self):
        """Angle embedding feature map + adjoint for kernel evaluation."""
        dev = self.device
        n   = self.n_qubits

        @qml.qnode(dev)
        def kernel_circuit(x1, x2):
            # Encode x1
            qml.AngleEmbedding(x1, wires=range(n), rotation="Y")
            for i in range(n - 1):
                qml.CNOT(wires=[i, i + 1])
            # Adjoint encode x2
            qml.adjoint(qml.AngleEmbedding)(x2, wires=range(n), rotation="Y")
            for i in range(n - 2, -1, -1):
                qml.CNOT(wires=[i, i + 1])
            return qml.probs(wires=range(n))

        def kernel_value(x1, x2):
            probs = kernel_circuit(x1, x2)
            return float(probs[0])   # |00…0⟩ overlap = quantum kernel

        self.kernel_circuit = kernel_circuit
        self.kernel_value   = kernel_value

    def _kernel_matrix(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """Build full N×M kernel matrix."""
        n1, n2 = len(X1), len(X2)
        K = np.zeros((n1, n2))
        total = n1 * n2
        done  = 0
        for i, x1 in enumerate(X1):
            for j, x2 in enumerate(X2):
                K[i, j] = self.kernel_value(x1, x2)
                done += 1
                if done % max(1, total // 20) == 0:
                    print(f"    kernel: {done}/{total} ({100*done/total:.0f}%)", end="\r")
        print()
        return K

    def fit(self, X: np.ndarray, y: np.ndarray):
        print(f"  Training {self.name} – building train kernel …")
        # Clip features to [0, π] for angle embedding
        self.X_train = np.clip(X, 0, np.pi)
        self.y_train = y
        K_train = self._kernel_matrix(self.X_train, self.X_train)
        self.svm.fit(K_train, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_test = np.clip(X, 0, np.pi)
        K_test = self._kernel_matrix(X_test, self.X_train)
        return self.svm.predict(K_test)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        print(f"  Evaluating {self.name} – building test kernel …")
        y_pred = self.predict(X)
        return evaluate(y, y_pred, self.name)


# ────────────────────────────────────────────────────────────────────────────
#  2. VQC – Variational Quantum Classifier
#     Paper: Section 3.3, "VQC is a hybrid quantum-classical method that uses
#            parameterized quantum circuits… combined with classical optimizers."
# ────────────────────────────────────────────────────────────────────────────

class VQC:
    """
    Variational Quantum Classifier:
      - Angle embedding for data encoding
      - Strongly-entangling ansatz (trainable layers)
      - Classical Adam optimizer updates parameters

    Paper reference: Table 3, Gong et al. (2022) – 97.2% on NSL-KDD.
    """

    def __init__(
        self,
        n_qubits: int = 8,
        n_layers: int = 2,
        n_epochs: int = 30,
        batch_size: int = 32,
        lr: float = 0.01,
    ):
        self.n_qubits   = n_qubits
        self.n_layers   = n_layers
        self.n_epochs   = n_epochs
        self.batch_size = batch_size
        self.lr         = lr
        self.name       = f"VQC ({n_qubits}q, {n_layers}L)"
        self.losses     = []
        self._build()

    def _build(self):
        dev = qml.device("default.qubit", wires=self.n_qubits)
        n   = self.n_qubits
        l   = self.n_layers

        # Initialise parameters: shape (n_layers, n_qubits, 3) – 3 rotations per qubit
        self.params = pnp.random.uniform(
            0, 2 * np.pi, size=(l, n, 3), requires_grad=True
        )

        @qml.qnode(dev, interface="autograd")
        def circuit(x, params):
            # 1. Encode input via angle embedding
            qml.AngleEmbedding(x, wires=range(n), rotation="Y")
            # 2. Variational ansatz (strongly entangling layers)
            qml.StronglyEntanglingLayers(params, wires=range(n))
            # 3. Measure first qubit – binary classification
            return qml.expval(qml.PauliZ(0))

        self.circuit = circuit

    @staticmethod
    def _label_to_angle(y: np.ndarray) -> np.ndarray:
        """Map {0,1} labels to {+1,-1} for PauliZ expectation."""
        return np.where(y == 0, 1.0, -1.0)

    def _loss(self, params, X_batch, y_batch):
        predictions = pnp.array([self.circuit(x, params) for x in X_batch])
        targets     = pnp.array(self._label_to_angle(y_batch))
        return pnp.mean((predictions - targets) ** 2)

    def fit(self, X: np.ndarray, y: np.ndarray):
        print(f"  Training {self.name} for {self.n_epochs} epochs …")
        X_scaled = np.clip(X, 0, np.pi)
        opt      = qml.AdamOptimizer(stepsize=self.lr)
        n        = len(X_scaled)

        for epoch in range(self.n_epochs):
            # Mini-batch
            idx     = np.random.permutation(n)
            X_shuf  = X_scaled[idx]
            y_shuf  = y[idx]
            epoch_loss = 0.0
            n_batches  = max(1, n // self.batch_size)

            for b in range(n_batches):
                sl      = slice(b * self.batch_size, (b + 1) * self.batch_size)
                Xb, yb  = X_shuf[sl], y_shuf[sl]
                if len(Xb) == 0:
                    continue
                self.params, loss_val = opt.step_and_cost(
                    lambda p: self._loss(p, Xb, yb), self.params
                )
                epoch_loss += float(loss_val)

            avg_loss = epoch_loss / n_batches
            self.losses.append(avg_loss)
            print(f"    Epoch {epoch+1:03d}/{self.n_epochs}  loss={avg_loss:.4f}")

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_scaled = np.clip(X, 0, np.pi)
        raw = np.array([float(self.circuit(x, self.params)) for x in X_scaled])
        # Map [-1, +1] → [0, 1] probability for class 1
        return (1 - raw) / 2

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_pred = self.predict(X)
        return evaluate(y, y_pred, self.name)


# ────────────────────────────────────────────────────────────────────────────
#  3. Hybrid QNN – Quantum Neural Network
#     Paper: Section 3.3, "QCNN adapts classical CNNs to operate on quantum
#            data… often outperforming classical CNNs."
#     Implementation: classical MLP → quantum variational layer → output
# ────────────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import pennylane as qml
from pennylane import qnn as pqnn


class HybridQNN(nn.Module):
    """
    Hybrid classical-quantum neural network:
      Classical dense layers → quantum variational circuit → output

    Paper reference: Section 4.3, QHDNN; Kadry et al. (2023) – 98.5% on UNSW-NB15.
    """

    def __init__(self, n_features: int = 8, n_qubits: int = 8, n_layers: int = 2):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.name = f"Hybrid QNN ({n_qubits}q, {n_layers}L)"

        # Classical pre-processing layers
        self.classical_pre = nn.Sequential(
            nn.Linear(n_features, 16),
            nn.ReLU(),
            nn.Linear(16, n_qubits),
            nn.Tanh(),   # outputs in [-1,1], scaled to [0, π] before embedding
        )

        # Quantum device and circuit
        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch")
        def q_circuit(inputs, weights):
            qml.AngleEmbedding(inputs * np.pi, wires=range(n_qubits), rotation="Y")
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.qlayer = pqnn.TorchLayer(q_circuit, weight_shapes)

        # Classical output head
        self.classical_out = nn.Sequential(
            nn.Linear(n_qubits, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.classical_pre(x)
        x = self.qlayer(x)
        x = self.classical_out(x)
        return x.squeeze(-1)


class HybridQNNTrainer:
    """
    Training wrapper for HybridQNN with PyTorch.
    """

    def __init__(
        self,
        n_features: int = 8,
        n_qubits:   int = 8,
        n_layers:   int = 2,
        n_epochs:   int = 20,
        batch_size: int = 64,
        lr:         float = 1e-3,
    ):
        self.n_epochs   = n_epochs
        self.batch_size = batch_size
        self.model      = HybridQNN(n_features, n_qubits, n_layers)
        self.optimizer  = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.criterion  = nn.BCELoss()
        self.name       = self.model.name
        self.losses     = []

    def fit(self, X: np.ndarray, y: np.ndarray):
        print(f"  Training {self.name} for {self.n_epochs} epochs …")
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        dataset = torch.utils.data.TensorDataset(Xt, yt)
        loader  = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )
        self.model.train()
        for epoch in range(self.n_epochs):
            epoch_loss = 0.0
            for Xb, yb in loader:
                self.optimizer.zero_grad()
                pred = self.model(Xb)
                loss = self.criterion(pred, yb)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()
            avg = epoch_loss / len(loader)
            self.losses.append(avg)
            print(f"    Epoch {epoch+1:03d}/{self.n_epochs}  loss={avg:.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            Xt   = torch.tensor(X, dtype=torch.float32)
            prob = self.model(Xt).numpy()
        return (prob >= 0.5).astype(int)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_pred = self.predict(X)
        return evaluate(y, y_pred, self.name)
