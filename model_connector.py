"""Jembatan penghubung antara antarmuka dashboard Streamlit (app.py) dan modul MLP (mlp_core.py).

Saat ini modul ini beroperasi dalam MODE PLACEHOLDER (koneksi ke model MLP & file
data asli diputus sementara) agar UI dashboard dapat dijalankan secara independen.
Rekan tim yang bertugas melakukan integrasi model cukup melengkapi 4 fungsi di file ini
sesuai komentar `# TODO` tanpa perlu menyentuh app.py, styles.css, atau ui_components.py.
"""
from __future__ import annotations

import pandas as pd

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
        Saat mode placeholder aktif, mengembalikan `None`.
        Setelah disambungkan, mengembalikan tuple `(model, scaler, encoder)`.
    """
    # TODO: panggil load_artifacts() dari mlp_core.py
    # Contoh implementasi saat integrasi:
    #     from mlp_core import load_artifacts
    #     return load_artifacts()
    return None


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
        Saat mode placeholder aktif, mengembalikan nilai dummy statis `[0.05, 0.15, 0.80]`.
    """
    # Pastikan urutan parameter selalu mengikuti FEATURE_ORDER sebelum dikirim ke model
    _ordered_row = [[float(features_dict[name]) for name in FEATURE_ORDER]]

    # TODO: ubah ke urutan fitur model dan panggil predict_proba() dari mlp_core.py
    # Contoh implementasi saat integrasi:
    #     from mlp_core import predict_proba
    #     bundle = load_model_bundle()
    #     if bundle is not None:
    #         model, scaler, _ = bundle
    #         return [float(p) for p in predict_proba(_ordered_row, model, scaler)[0]]
    _ = _ordered_row
    return [0.05, 0.15, 0.80]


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
    # TODO: baca file asli dari folder results/
    # Contoh implementasi saat integrasi:
    #     import json
    #     from pathlib import Path
    #     res_dir = Path(__file__).resolve().parent / "results"
    #     return {
    #         "metrics": json.loads((res_dir / "metrics.json").read_text(encoding="utf-8")),
    #         "history_df": pd.read_csv(res_dir / "training_history.csv"),
    #         "exp_df": pd.read_csv(res_dir / "experiment_results.csv"),
    #         "comp_df": pd.read_csv(res_dir / "model_comparison.csv"),
    #         "group_cls_df": pd.read_csv(res_dir / "group_cv_per_class.csv", index_col=0),
    #     }

    placeholder_metrics = {
        "config": {"hidden": 7, "lr": 0.5, "epochs": 1000},
        "n_total": 1059,
        "n_unique": 83,
        "n_dup": 976,
        "n_train": 847,
        "n_test": 212,
        "train_loss": 0.035,
        "train_accuracy": 0.986,
        "cv_f1": 0.8045,
        "test": {
            "accuracy": 0.967,
            "precision": 0.972,
            "recall": 0.957,
            "f1": 0.962,
        },
        "confusion_matrix": [
            [85, 1, 0],
            [0, 75, 0],
            [0, 6, 45],
        ],
        "classification_report": (
            "              precision    recall  f1-score   support\n\n"
            "         low     1.0000    0.9884    0.9942        86\n"
            "      medium     0.9146    1.0000    0.9554        75\n"
            "        high     1.0000    0.8824    0.9375        51\n\n"
            "    accuracy                         0.9670       212\n"
            "   macro avg     0.9715    0.9569    0.9624       212\n"
            "weighted avg     0.9701    0.9670    0.9668       212\n"
        ),
        "group_cv": {
            "accuracy": 0.686,
            "precision": 0.693,
            "recall": 0.704,
            "f1": 0.682,
        },
        "group_cv_std": {
            "accuracy": 0.085,
            "precision": 0.095,
            "recall": 0.092,
            "f1": 0.088,
        },
        "confusion_matrix_group": [
            [1159, 395, 591],
            [159, 1458, 253],
            [188, 78, 1014],
        ],
        "majority_baseline": 0.405,
    }

    placeholder_history_df = pd.DataFrame({
        "epoch": [1, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
        "loss": [1.05, 0.48, 0.27, 0.16, 0.11, 0.08, 0.06, 0.05, 0.042, 0.038, 0.035],
        "acc": [0.46, 0.79, 0.88, 0.93, 0.955, 0.968, 0.975, 0.980, 0.983, 0.985, 0.986],
    })

    exp_rows = []
    for ep in [100, 300, 1000]:
        for h in [5, 7, 10, 14]:
            for lr in [0.01, 0.1, 0.5]:
                is_best = ep == 1000 and h == 7 and lr == 0.5
                cv_f1 = 0.8045 if is_best else round(min(0.79, 0.28 + 0.16 * (ep / 1000) + 0.34 * lr + (0.04 if h == 7 else 0.02)), 4)
                tr_loss = 0.035 if is_best else round(max(0.045, 0.72 - 0.25 * (ep / 1000) - 0.55 * lr), 4)
                test_acc = 0.967 if is_best else round(min(0.958, 0.55 + 0.15 * (ep / 1000) + 0.35 * lr), 4)
                test_f1 = 0.9624 if is_best else round(max(0.45, test_acc - 0.008), 4)
                exp_rows.append({
                    "hidden": h,
                    "learning_rate": lr,
                    "epoch": ep,
                    "cv_f1_mean": cv_f1,
                    "cv_f1_std": 0.055,
                    "cv_accuracy": round(cv_f1 + 0.01, 4),
                    "cv_loss": round(tr_loss + 0.08, 4),
                    "train_loss": tr_loss,
                    "train_accuracy": round(min(0.99, test_acc + 0.015), 4),
                    "test_accuracy": test_acc,
                    "test_precision": round(min(0.99, test_acc + 0.004), 4),
                    "test_recall": round(max(0.45, test_acc - 0.01), 4),
                    "test_f1": test_f1,
                })
    placeholder_exp_df = pd.DataFrame(exp_rows)

    placeholder_comp_df = pd.DataFrame([
        {"model": "MLP NumPy (Softmax + CCE)", "cv_macro_f1": 0.8045, "accuracy": 0.9670, "precision": 0.9715, "recall": 0.9569, "f1": 0.9624},
        {"model": "MLP NumPy (Sigmoid + MSE, materi)", "cv_macro_f1": 0.7610, "accuracy": 0.9434, "precision": 0.9450, "recall": 0.9380, "f1": 0.9410},
        {"model": "Single layer (tanpa hidden)", "cv_macro_f1": 0.6240, "accuracy": 0.8066, "precision": 0.8120, "recall": 0.7950, "f1": 0.8010},
        {"model": "Scikit-learn MLPClassifier", "cv_macro_f1": 0.7980, "accuracy": 0.9623, "precision": 0.9660, "recall": 0.9510, "f1": 0.9570},
    ])

    placeholder_group_cls_df = pd.DataFrame(
        {
            "precision": [0.7696, 0.7550, 0.5458],
            "recall": [0.5403, 0.7797, 0.7922],
            "f1": [0.6349, 0.7672, 0.6463],
        },
        index=["Low", "Medium", "High"],
    )

    return {
        "metrics": placeholder_metrics,
        "history_df": placeholder_history_df,
        "exp_df": placeholder_exp_df,
        "comp_df": placeholder_comp_df,
        "group_cls_df": placeholder_group_cls_df,
    }


def load_dataset_df() -> pd.DataFrame:
    """Memuat DataFrame dataset mutu susu dengan 8 kolom bersih (7 fitur + Grade).

    Sumber file asli yang harus dibaca:
    - `data/milknew.csv` (perhatikan: kolom asli `Temprature` di-rename ke `Temperature`
      dan spasi ekstra pada nama kolom `Fat ` dibersihkan dengan `.str.strip()`).

    Returns:
        DataFrame dengan 8 kolom:
        `pH`, `Temperature`, `Taste`, `Odor`, `Fat`, `Turbidity`, `Colour`, `Grade`.
        Saat mode placeholder aktif, mengembalikan 7 baris sampel dummy perwakilan 3 kelas.
    """
    # TODO: baca data/milknew.csv dan bersihkan nama kolom
    # Contoh implementasi saat integrasi:
    #     from pathlib import Path
    #     csv_path = Path(__file__).resolve().parent / "data" / "milknew.csv"
    #     df = pd.read_csv(csv_path)
    #     df.columns = df.columns.str.strip()
    #     df = df.rename(columns={"Temprature": "Temperature"})
    #     df["Grade"] = df["Grade"].str.strip().str.lower()
    #     return df

    return pd.DataFrame([
        {"pH": 6.6, "Temperature": 35, "Taste": 1, "Odor": 0, "Fat": 1, "Turbidity": 0, "Colour": 254, "Grade": "high"},
        {"pH": 6.6, "Temperature": 36, "Taste": 0, "Odor": 1, "Fat": 1, "Turbidity": 1, "Colour": 253, "Grade": "high"},
        {"pH": 6.8, "Temperature": 40, "Taste": 1, "Odor": 1, "Fat": 1, "Turbidity": 0, "Colour": 255, "Grade": "high"},
        {"pH": 6.5, "Temperature": 38, "Taste": 0, "Odor": 0, "Fat": 0, "Turbidity": 0, "Colour": 255, "Grade": "medium"},
        {"pH": 6.6, "Temperature": 43, "Taste": 1, "Odor": 0, "Fat": 1, "Turbidity": 1, "Colour": 250, "Grade": "medium"},
        {"pH": 8.6, "Temperature": 55, "Taste": 0, "Odor": 1, "Fat": 1, "Turbidity": 1, "Colour": 255, "Grade": "low"},
        {"pH": 3.0, "Temperature": 40, "Taste": 1, "Odor": 1, "Fat": 1, "Turbidity": 1, "Colour": 255, "Grade": "low"},
    ])
