"""Dashboard Streamlit - Klasifikasi Mutu Susu Segar dengan MLP.  Jalankan: streamlit run app.py"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from mlp_core import load_artifacts, predict_proba

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
COLORS = ["#D55E00", "#E69F00", "#0072B2"]
BINARY = ["Taste", "Odor", "Fat", "Turbidity"]
DEFAULTS = {"pH": 6.6, "Temperature": 35, "Taste": 1, "Odor": 0, "Fat": 1, "Turbidity": 0, "Colour": 254}

st.set_page_config(page_title="Mutu Susu - MLP", page_icon="🥛", layout="wide")


@st.cache_resource
def get_artifacts():
    return load_artifacts()


@st.cache_data
def get_data():
    df = pd.read_csv(BASE / "data" / "milknew.csv")
    df.columns = df.columns.str.strip()
    df = df.rename(columns={"Temprature": "Temperature"})
    df["Grade"] = df["Grade"].str.strip().str.lower()
    return df


@st.cache_data
def get_metrics():
    return json.loads((RESULTS / "metrics.json").read_text())


def bar_chart(labels, values, title, fmt="%.0f"):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bars = ax.bar(labels, values, color=COLORS)
    ax.bar_label(bars, fmt=fmt)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.15)
    st.pyplot(fig)
    plt.close(fig)


try:
    model, scaler, encoder = get_artifacts()
    df, m = get_data(), get_metrics()
except FileNotFoundError as err:
    st.error(f"Berkas tidak ditemukan: {err.filename}. Jalankan notebook dahulu agar folder models/ dan results/ terisi.")
    st.stop()

FEATURES, LABELS, CLASSES, CFG = model["features"], encoder["labels"], encoder["classes"], model["config"]
ARCH = f"7 - {CFG['hidden']} - 3"


def page_home():
    st.title("🥛 Klasifikasi Mutu Susu Segar")
    st.subheader("Milk Quality Grading menggunakan Multi-Layer Perceptron (MLP)")
    st.write("Pemeriksaan mutu susu secara manual membutuhkan waktu dan bisa tidak konsisten. "
             "Sistem ini mempelajari hubungan tujuh parameter fisik-kimia dengan kategori mutu "
             "**Low**, **Medium**, dan **High**.")
    c = st.columns(4)
    c[0].metric("Total sampel", m["n_total"])
    c[1].metric("Kombinasi unik", m["n_unique"])
    c[2].metric("Arsitektur", ARCH)
    c[3].metric("Akurasi test 80/20", f"{m['test']['accuracy']:.1%}")
    st.warning(f"Akurasi pada kombinasi yang **belum pernah dilihat** model hanya sekitar "
               f"**{m['group_cv']['accuracy']:.1%}**. Lihat halaman Evaluasi Model.")
    st.markdown("**Tujuan:** mendemonstrasikan implementasi MLP (NumPy, dari nol) untuk klasifikasi mutu susu.")
    st.markdown(f"**Metode:** Sigmoid pada hidden layer, Softmax pada output, Cross-Entropy, mini-batch gradient "
                f"descent. Learning rate {CFG['lr']}, {CFG['epochs']} epoch.")
    st.image(str(RESULTS / "architecture.png"), caption=f"Arsitektur model {ARCH}")


def page_dataset():
    st.title("Dataset")
    st.caption("Milk Quality Prediction - Kaggle (cpluzshrijayan), milknew.csv")
    c = st.columns(3)
    c[0].metric("Total baris", len(df))
    c[1].metric("Jumlah fitur", len(FEATURES))
    c[2].metric("Baris duplikat", m["n_dup"])
    counts = df["Grade"].value_counts().reindex(CLASSES)
    left, right = st.columns(2)
    with left:
        bar_chart(LABELS, counts.values, "Distribusi kelas")
    with right:
        feature = st.selectbox("Rata-rata fitur per kelas", FEATURES)
        bar_chart(LABELS, df.groupby("Grade")[feature].mean().reindex(CLASSES).values, f"Rata-rata {feature}", "%.2f")
    st.subheader("Informasi fitur")
    st.table(pd.DataFrame({
        "Fitur": FEATURES,
        "Keterangan": ["Tingkat keasaman", "Suhu susu (°C)", "Penilaian rasa", "Penilaian aroma",
                       "Indikator lemak", "Indikator kekeruhan", "Nilai warna"],
        "Jenis": ["Numerik", "Numerik", "Biner", "Biner", "Biner", "Biner", "Numerik"]}))
    st.subheader("Statistik deskriptif")
    st.dataframe(df[FEATURES].describe().T.round(3))
    st.subheader("Contoh data")
    st.dataframe(df.head(20))


def page_evaluation():
    st.title("Evaluasi Model")
    split, unseen = st.tabs(["Split 80/20 (per baris)", "Kombinasi belum pernah dilihat"])
    for tab, res in [(split, m["test"]), (unseen, m["group_cv"])]:
        with tab:
            c = st.columns(4)
            for col, (name, key) in zip(c, [("Accuracy", "accuracy"), ("Precision (macro)", "precision"),
                                           ("Recall (macro)", "recall"), ("F1 (macro)", "f1")]):
                col.metric(name, f"{res[key]:.1%}")
    with split:
        st.info(f"{m['test_seen_in_train']:.1%} baris uji memiliki kembaran identik di data latih, "
                "sehingga angka ini cenderung terlalu optimistis.")
        left, right = st.columns(2)
        left.image(str(RESULTS / "confusion_matrix.png"))
        right.image(str(RESULTS / "training_loss.png"))
        right.image(str(RESULTS / "training_accuracy.png"))
        st.subheader("Classification report")
        st.code(m["classification_report"])
    with unseen:
        st.write("Group Cross-Validation 5-fold, diulang 5 kali: baris identik tidak pernah terpisah "
                 "antara data latih dan data uji.")
        left, right = st.columns(2)
        left.image(str(RESULTS / "confusion_matrix_group.png"))
        right.dataframe(pd.read_csv(RESULTS / "group_cv_per_class.csv", index_col=0).round(3))
        right.write(f"Baseline menebak kelas terbanyak: {m['majority_baseline']:.1%}")
    st.subheader("Perbandingan eksperimen (36 konfigurasi)")
    st.caption("Model dipilih dari F1 validasi (cv_f1_mean), bukan dari data test.")
    exp = pd.read_csv(RESULTS / "experiment_results.csv")
    st.dataframe(exp.sort_values("cv_f1_mean", ascending=False).round(4))
    st.image(str(RESULTS / "experiment_heatmap.png"))
    st.subheader("Pembanding metode")
    st.dataframe(pd.read_csv(RESULTS / "model_comparison.csv").round(4))


def reset_inputs():
    for key, value in DEFAULTS.items():
        st.session_state[key] = value
    st.session_state.pop("result", None)


def page_predict():
    st.title("Prediksi Mutu Susu")
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)
    st.caption("Nilai biner mengikuti penanda pada dataset: 1 = memenuhi kondisi optimal/baik menurut penilaian "
               "pada data, 0 = tidak. Periksa deskripsi dataset di Kaggle untuk definisinya.")
    with st.form("form"):
        left, right = st.columns(2)
        with left:
            st.slider("pH", 3.0, 9.5, step=0.1, key="pH")
            st.slider("Temperature (°C)", 34, 90, key="Temperature")
            st.slider("Colour", 240, 255, key="Colour")
        with right:
            for name in BINARY:
                st.radio(name, [0, 1], key=name, horizontal=True,
                         format_func=lambda v: "1 (ya / optimal)" if v else "0 (tidak)")
        submitted = st.form_submit_button("Prediksi Mutu Susu", type="primary")
    st.button("Reset input", on_click=reset_inputs)
    if submitted:
        values = [round(float(st.session_state[f]), 1) for f in FEATURES]   # urutan sama dengan training
        proba = predict_proba([values], model, scaler)[0]
        st.session_state["result"] = (values, proba.tolist())
    if "result" not in st.session_state:
        return
    values, proba = st.session_state["result"]
    best = max(range(3), key=lambda i: proba[i])
    box = [st.error, st.warning, st.success][best]
    box(f"### Hasil prediksi: {LABELS[best]}  (probabilitas {proba[best]:.1%})")
    c = st.columns(3)
    for col, label, p in zip(c, LABELS, proba):
        col.metric(label, f"{p:.2%}")
    bar_chart(LABELS, [p * 100 for p in proba], "Probabilitas per kelas (%)", "%.1f")
    meaning = ["Model menilai pola ini paling mirip sampel bermutu rendah. Sampel layak diperiksa lebih lanjut.",
               "Model menilai pola ini paling mirip sampel bermutu menengah.",
               "Model menilai pola ini paling mirip sampel bermutu tinggi. Ini bukan jaminan aman dikonsumsi."]
    st.write("**Interpretasi:** " + meaning[best])
    if not (df[FEATURES] == values).all(axis=1).any():
        st.info(f"Kombinasi input ini tidak ada di dataset. Pada pola baru, akurasi model hanya sekitar "
                f"{m['group_cv']['accuracy']:.0%}, walaupun probabilitasnya bisa terlihat tinggi.")
    st.subheader("Ringkasan parameter input")
    st.table(pd.DataFrame({"Parameter": FEATURES, "Nilai": [f"{v:g}" for v in values]}))


def page_about():
    st.title("Tentang")
    st.markdown(f"""
**Multi-Layer Perceptron** adalah jaringan saraf dengan lapisan input, satu atau lebih hidden layer, dan output.

**Proses klasifikasi**
1. Tujuh nilai input dinormalisasi dengan Min-Max scaler hasil training.
2. Forward propagation: hidden layer ({CFG['hidden']} neuron, Sigmoid) lalu output (3 neuron, Softmax).
3. Kelas dengan probabilitas tertinggi menjadi hasil prediksi.

Saat training, bobot diperbarui dengan backpropagation dan gradient descent. Dashboard **tidak** melatih ulang model.

**Dataset:** {m['n_total']} baris ({m['n_unique']} kombinasi unik), 7 fitur, 3 kelas.

**Batasan penggunaan**
- Sedikit kombinasi unik, sehingga kemampuan generalisasi terbatas.
- Hanya berlaku pada rentang nilai di dataset.
- Tidak mengukur bakteri, antibiotik, atau pemalsuan susu.
""")
    st.warning("**Disclaimer:** prediksi merupakan hasil model berdasarkan dataset penelitian, bukan sertifikasi "
               "keamanan pangan dan bukan pengganti pengujian laboratorium.")


PAGES = {"Beranda": page_home, "Dataset": page_dataset, "Evaluasi Model": page_evaluation,
         "Prediksi Mutu Susu": page_predict, "Tentang": page_about}
st.sidebar.title("Navigasi")
choice = st.sidebar.radio("Pilih halaman", list(PAGES))
st.sidebar.caption("Proyek Workshop Kecerdasan Komputasional")
PAGES[choice]()
