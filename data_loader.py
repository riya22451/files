"""
data_loader.py
--------------
Downloads and preprocesses the NSL-KDD dataset.
Handles feature encoding, normalization, and PCA reduction
to fit limited qubit resources (as described in Section 5.1 of the paper).
"""

import os
import io
import requests
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

# ── NSL-KDD column names ──────────────────────────────────────────────────────
COLUMNS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
    "wrong_fragment","urgent","hot","num_failed_logins","logged_in",
    "num_compromised","root_shell","su_attempted","num_root","num_file_creations",
    "num_shells","num_access_files","num_outbound_cmds","is_host_login",
    "is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
    "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
]

CATEGORICAL = ["protocol_type", "service", "flag"]

# NSL-KDD download URLs
TRAIN_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt"
TEST_URL  = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt"

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def _download(url: str, dest: str):
    """Download a file if not already cached."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        print(f"  [cache] {os.path.basename(dest)}")
        return
    print(f"  [download] {url}")
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    with open(dest, "wb") as f:
        f.write(r.content)
    print(f"  [saved]  {dest}")


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return raw train / test DataFrames."""
    train_path = os.path.join(DATA_DIR, "KDDTrain+.txt")
    test_path  = os.path.join(DATA_DIR, "KDDTest+.txt")
    _download(TRAIN_URL, train_path)
    _download(TEST_URL,  test_path)
    train = pd.read_csv(train_path, names=COLUMNS)
    test  = pd.read_csv(test_path,  names=COLUMNS)
    return train, test


def binarize_labels(series: pd.Series) -> pd.Series:
    """Convert multi-class labels to binary: 'normal' → 0, attack → 1."""
    return (series != "normal").astype(int)


def preprocess(n_components: int = 8) -> dict:
    """
    Full preprocessing pipeline (Section 5.1 of the paper):
      1. Load NSL-KDD
      2. Encode categoricals
      3. Binarise labels
      4. Normalise features (MinMax)
      5. Reduce with PCA to n_components (fits qubit budget)

    Returns
    -------
    dict with keys:
        X_train, X_test  – numpy arrays, shape (N, n_components)
        y_train, y_test  – numpy arrays, shape (N,)
        scaler, pca      – fitted transformers (for inference)
        feature_names    – list[str]
        label_encoder    – dict of LabelEncoders
    """
    print("── Loading NSL-KDD dataset ──")
    train_df, test_df = load_raw()

    # Drop 'difficulty' column
    train_df = train_df.drop(columns=["difficulty"])
    test_df  = test_df.drop(columns=["difficulty"])

    # Encode categoricals
    encoders = {}
    for col in CATEGORICAL:
        le = LabelEncoder()
        combined = pd.concat([train_df[col], test_df[col]])
        le.fit(combined)
        train_df[col] = le.transform(train_df[col])
        test_df[col]  = le.transform(test_df[col])
        encoders[col] = le

    # Binarise labels
    y_train = binarize_labels(train_df["label"]).values
    y_test  = binarize_labels(test_df["label"]).values
    train_df = train_df.drop(columns=["label"])
    test_df  = test_df.drop(columns=["label"])

    feature_names = list(train_df.columns)

    X_train = train_df.values.astype(np.float32)
    X_test  = test_df.values.astype(np.float32)

    # Normalise
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # PCA – reduce to n_components (qubit budget)
    pca = PCA(n_components=n_components, random_state=42)
    X_train = pca.fit_transform(X_train)
    X_test  = pca.transform(X_test)

    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"  PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}")
    print(f"  Label distribution (train) – 0:{(y_train==0).sum()}  1:{(y_train==1).sum()}")

    return {
        "X_train": X_train,
        "X_test":  X_test,
        "y_train": y_train,
        "y_test":  y_test,
        "scaler":  scaler,
        "pca":     pca,
        "feature_names": feature_names,
        "label_encoders": encoders,
    }
