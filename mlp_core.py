"""Forward propagation yang sama persis dengan notebook + pemuatan artefak hasil training."""
import pickle
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def load_artifacts():
    """Muat model, scaler, dan pemetaan kelas hasil notebook (tanpa training ulang)."""
    out = []
    for name in ["mlp_model.pkl", "scaler.pkl", "label_encoder.pkl"]:
        with open(BASE / "models" / name, "rb") as f:
            out.append(pickle.load(f))
    return tuple(out)


def predict_proba(rows, model, scaler):
    """rows: array (n, 7) nilai ASLI dengan urutan kolom = model['features']."""
    X = scaler.transform(np.asarray(rows, dtype=float))   # transform saja, tidak fit ulang
    w = model["weights"]
    hidden = sigmoid(X @ w["W1"] + w["b1"])
    return softmax(hidden @ w["W2"] + w["b2"])
