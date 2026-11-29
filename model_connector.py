"""Jembatan penghubung antara antarmuka dashboard Streamlit (app.py) dan modul MLP (mlp_core.py).

Saat ini modul ini beroperasi dalam MODE PLACEHOLDER (koneksi ke model MLP & file
data asli diputus sementara) agar UI dashboard dapat dijalankan secara independen.
Rekan tim yang bertugas melakukan integrasi model cukup melengkapi 4 fungsi di file ini
sesuai komentar `# TODO` tanpa perlu menyentuh app.py, styles.css, atau ui_components.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mlp_core import load_artifacts, predict_proba

BASE_DIR = Path(__file__).resolve().parent

# Urutan kolom fitur standar sesuai pelatihan di mlp_core.py & models/mlp_model.pkl
FEATURE_ORDER = ["pH", "Temperature", "Taste", "Odor", "Fat", "Turbidity", "Colour"]


def load_model_bundle():
    """Memuat artefak model MLP terlatih, scaler Min-Max, dan label encoder.

    Sumber file asli yang harus dibaca:
    - `mlp_core.py` -> fungsi `load_artifacts()`
    - `models/mlp_model.pkl`
    - `models/scaler.pkl`
    - `models/label_encoder.pkl`

    Returns:
        Tuple `(model, scaler, encoder)`.
    """
    return load_artifacts()


def run_prediction(features_dict: dict[str, float]) -> list[float]:
    """Menjalankan inferensi probabilitas kelas mutu susu (Low, Medium, High).

    Sumber file asli yang dipakai:
    - `mlp_core.py` -> fungsi `predict_proba(rows, model, scaler)`
    - `models/mlp_model.pkl` dan `models/scaler.pkl`

    Args:
        features_dict: Kamus berisi 7 parameter input sampel:
            `pH`, `Temperature`, `Taste`, `Odor`, `Fat`, `Turbidity`, `Colour`.

    Returns:
        List berisi 3 probabilitas Softmax berurutan untuk kelas `[low, medium, high]`.
    """
    # Pastikan urutan parameter selalu mengikuti FEATURE_ORDER sebelum dikirim ke model
    ordered_row = [[float(features_dict[name]) for name in FEATURE_ORDER]]
    model, scaler, _ = load_model_bundle()
    return [float(p) for p in predict_proba(ordered_row, model, scaler)[0]]


def load_evaluation_data() -> dict:
    """Memuat metrik evaluasi model, riwayat training, hasil 36 eksperimen, dan benchmark.

    Sumber file asli yang harus dibaca dari folder `results/`:
    - `results/metrics.json`
    - `results/training_history.csv`
    - `results/experiment_results.csv`
    - `results/model_comparison.csv`
    - `results/group_cv_per_class.csv`

    Returns:
        Dictionary dengan 5 kunci:
        - `metrics` (dict): isi metrik split 80:20, Group CV, confusion matrix, & report.
        - `history_df` (pd.DataFrame): kolom `epoch`, `loss`, `acc`.
        - `exp_df` (pd.DataFrame): hasil 36 kombinasi eksperimen hyperparameter.
        - `comp_df` (pd.DataFrame): tabel pembanding antar metode/baseline.
        - `group_cls_df` (pd.DataFrame): metrik Group CV per kelas (index `Low/Medium/High`).
    """
    res_dir = BASE_DIR / "results"
    return {
        "metrics": json.loads((res_dir / "metrics.json").read_text(encoding="utf-8")),
        "history_df": pd.read_csv(res_dir / "training_history.csv"),
        "exp_df": pd.read_csv(res_dir / "experiment_results.csv"),
        "comp_df": pd.read_csv(res_dir / "model_comparison.csv"),
        "group_cls_df": pd.read_csv(res_dir / "group_cv_per_class.csv", index_col=0),
    }


def load_dataset_df() -> pd.DataFrame:
    """Memuat DataFrame dataset mutu susu dengan 8 kolom bersih (7 fitur + Grade).

    Sumber file asli yang harus dibaca:
    - `data/milknew.csv` (perhatikan: kolom asli `Temprature` di-rename ke `Temperature`
      dan spasi ekstra pada nama kolom `Fat ` dibersihkan dengan `.str.strip()`).

    Returns:
        DataFrame dengan 8 kolom:
        `pH`, `Temperature`, `Taste`, `Odor`, `Fat`, `Turbidity`, `Colour`, `Grade`.
    """
    csv_path = BASE_DIR / "data" / "milknew.csv"
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df = df.rename(columns={"Temprature": "Temperature"})
    df["Grade"] = df["Grade"].str.strip().str.lower()
    return df
