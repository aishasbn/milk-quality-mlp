# Panduan Integrasi Model MLP ke Dashboard MilkQC

Dokumen ini memandu anggota tim yang bertugas menyambungkan kembali model Multi-Layer Perceptron (MLP) dan data evaluasi asli ke UI Dashboard Streamlit tanpa perlu mengubah tampilan visual.

## Struktur Folder & File Proyek

- **File UI (JANGAN DIUBAH — sudah final & terverifikasi):**
  - `app.py` — alur halaman, widget input, dan layout 3 halaman (`Prediksi Sampel`, `Evaluasi MLP`, `Info Dataset`).
  - `styles.css` — seluruh styling Fresh Dairy Blue, 4-tier rounded cards, dan responsivitas.
  - `ui_components.py` — komponen HTML/SVG (Hero Output Card, Confusion Matrix, tabel, grafik Plotly).
  - `.streamlit/config.toml` & `assets/milk_bottle.png` — konfigurasi tema Streamlit & aset foto sidebar.
- **File Model & Data Asli (SUDAH SIAP PAKAI — jangan dihapus/ditimpa):**
  - `mlp_core.py` — utilitas pemuat model (`load_artifacts`) dan inferensi (`predict_proba`).
  - `models/` — berisi `mlp_model.pkl`, `scaler.pkl`, dan `label_encoder.pkl`.
  - `data/milknew.csv` — dataset lengkap Milk Quality Prediction (1.059 baris).
  - `results/` — berisi `metrics.json`, `training_history.csv`, `experiment_results.csv`, `model_comparison.csv`, dan `group_cv_per_class.csv`.
- **File Jembatan Integrasi (YANG HARUS DIKERJAKAN):**
  - **`model_connector.py`** — satu-satunya file tempat menyambungkan model dan data asli ke dashboard.

---

## Checklist 4 Langkah Penyambungan Model

Buka `model_connector.py`, lalu kerjakan keempat fungsi yang memiliki tanda `# TODO` secara berurutan:

- [ ] **Langkah 1 — Sambungkan Pemuatan Model (`load_model_bundle()`)**
  - Hapus `return None` dan panggil `load_artifacts()` dari `mlp_core.py`.
  - Pastikan artefak `models/mlp_model.pkl`, `models/scaler.pkl`, dan `models/label_encoder.pkl` terbaca mengembalikan tuple `(model, scaler, encoder)`.

- [ ] **Langkah 2 — Sambungkan Inferensi Live (`run_prediction(features_dict)`)**
  - Ambil nilai 7 parameter sesuai `FEATURE_ORDER` (`["pH", "Temperature", "Taste", "Odor", "Fat", "Turbidity", "Colour"]`).
  - Hapus nilai dummy `[0.05, 0.15, 0.80]`, panggil `predict_proba(rows, model, scaler)` dari `mlp_core.py`, lalu kembalikan probabilitas `[p_low, p_medium, p_high]` sebagai list float.

- [ ] **Langkah 3 — Sambungkan Data Evaluasi (`load_evaluation_data()`)**
  - Ganti data placeholder dengan pembacaan file asli dari folder `results/`:
    `metrics.json`, `training_history.csv`, `experiment_results.csv`, `model_comparison.csv`, dan `group_cv_per_class.csv` (`index_col=0`).
  - Pertahankan nama 5 kunci return dict: `"metrics"`, `"history_df"`, `"exp_df"`, `"comp_df"`, `"group_cls_df"`.

- [ ] **Langkah 4 — Sambungkan Dataset Lengkap (`load_dataset_df()`)**
  - Baca `data/milknew.csv` dengan `pd.read_csv(...)`.
  - Bersihkan spasi nama kolom (`df.columns = df.columns.str.strip()`), rename `"Temprature"` menjadi `"Temperature"`, dan normalisasi kolom `"Grade"` ke huruf kecil (`.str.strip().str.lower()`).

---

## Cara Menjalankan & Menguji di `localhost:8501`

1. Masuk ke folder proyek `milk-quality-mlp` melalui terminal (PowerShell):
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py --server.port 8501
   ```
2. Buka `http://localhost:8501` di browser, lalu uji:
   - **Prediksi Sampel**: Coba klik `Preset High`, `Preset Medium`, `Preset Low`, lalu ubah `pH` secara manual dan klik **Analisis Mutu Susu** untuk memastikan probabilitas berubah sesuai hasil `predict_proba()`.
   - **Evaluasi MLP**: Cek angka KPI `Split 80:20` & `Kombinasi belum pernah dilihat`, kurva training, tabel 36 eksperimen, serta pembanding metode sama persis dengan isi `results/`.
   - **Info Dataset**: Pastikan KPI total baris menampilkan **1.059** sampel (`976` duplikat, `83` profil unik) dengan `0` error di browser maupun terminal.
