"""Dashboard Streamlit MilkQC - Klasifikasi Mutu Susu Segar Menggunakan Multi-Layer Perceptron (MLP)."""
import re
from pathlib import Path
import pandas as pd
import streamlit as st

from model_connector import (
    load_dataset_df,
    load_evaluation_data,
    load_model_bundle,
    run_prediction,
)
from ui_components import (
    load_css,
    make_bar_chart_figure,
    make_line_curve_figure,
    render_benchmark_cards_html,
    render_classification_report_html,
    render_confusion_matrix_html,
    render_dataset_describe_table_html,
    render_dataset_features_table_html,
    render_dataset_samples_table_html,
    render_group_cv_heatmaps_html,
    render_hero_output_card,
    render_kpi_card,
    render_page_header,
    render_sidebar_brand,
    render_sidebar_footer,
    render_top_experiments_table,
)

# =========================================================================
# 1. KONFIGURASI HALAMAN & PEMUATAN DATA (MELALUI model_connector.py)
# =========================================================================
BASE = Path(__file__).resolve().parent
ASSETS = BASE / "assets"

st.set_page_config(
    page_title="MilkQC • Klasifikasi Mutu Susu Segar (MLP)",
    page_icon="🥛",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_css(BASE / "styles.css")

PRESETS = {
    "Preset High": {"pH": 6.6, "Temperature": 35, "Colour": 254, "Taste": 1, "Odor": 0, "Fat": 1, "Turbidity": 0},
    "Preset Medium": {"pH": 6.5, "Temperature": 38, "Colour": 255, "Taste": 0, "Odor": 0, "Fat": 0, "Turbidity": 0},
    "Preset Low": {"pH": 8.6, "Temperature": 55, "Colour": 255, "Taste": 0, "Odor": 1, "Fat": 1, "Turbidity": 1},
}

BINARY_SPECS = [
    ("Taste", "Taste (Rasa)", {0: "0 Buruk", 1: "1 Baik"}),
    ("Odor", "Odor (Bau)", {0: "0 Buruk", 1: "1 Baik"}),
    ("Fat", "Fat (Lemak)", {0: "0 Rendah", 1: "1 Optimal"}),
    ("Turbidity", "Turbidity (Keruh)", {0: "0 Normal", 1: "1 Keruh"}),
]


@st.cache_resource
def get_model_bundle():
    """Cache bundel model/scaler/encoder (bernilai None saat mode placeholder)."""
    return load_model_bundle()


@st.cache_data
def get_dataset() -> pd.DataFrame:
    """Cache DataFrame dataset mutu susu dari model_connector."""
    return load_dataset_df()


@st.cache_data
def get_evaluation_bundle() -> dict:
    """Cache seluruh data metrik dan tabel evaluasi dari model_connector."""
    return load_evaluation_data()


try:
    model_bundle = get_model_bundle()
    df = get_dataset()
    eval_bundle = get_evaluation_bundle()
    metrics = eval_bundle["metrics"]
    history_df = eval_bundle["history_df"]
    exp_df = eval_bundle["exp_df"]
    comp_df = eval_bundle["comp_df"]
    group_cls_df = eval_bundle["group_cls_df"]
except Exception as err:
    st.error(f"Gagal memuat data melalui model_connector.py: {err}")
    st.stop()

if model_bundle is None:
    FEATURES = ["pH", "Temperature", "Taste", "Odor", "Fat", "Turbidity", "Colour"]
    CLASSES = ["low", "medium", "high"]
    LABELS = ["Low", "Medium", "High"]
    CFG = metrics.get("config", {"hidden": 7, "lr": 0.5, "epochs": 1000})
else:
    _model, _scaler, _encoder = model_bundle
    FEATURES = _model["features"]
    CLASSES = _encoder["classes"]
    LABELS = _encoder["labels"]
    CFG = _model["config"]


# =========================================================================
# 2. STATE & CALLBACK INTERAKSI PREDIKSI SAMPEL
# =========================================================================
def _update_active_prediction(row_vals: list[float] | None = None) -> None:
    if row_vals is None:
        features_dict = {feat: float(st.session_state[f"val_{feat}"]) for feat in FEATURES}
        row_vals = [features_dict[feat] for feat in FEATURES]
    else:
        features_dict = {feat: float(val) for feat, val in zip(FEATURES, row_vals)}

    proba = run_prediction(features_dict)
    st.session_state["active_prediction"] = {
        "inputs": list(row_vals),
        "proba": [float(p) for p in proba],
    }
    st.session_state["params_dirty"] = False


def _init_sample_state() -> None:
    defaults = PRESETS["Preset High"]
    if "val_pH" not in st.session_state or st.session_state.get("val_pH") is None:
        _apply_preset(defaults, "Preset High")
        return

    # Pastikan seluruh widget keys selalu sinkron dengan val_* setelah pindah halaman
    if st.session_state.get("s_pH") is None:
        st.session_state["s_pH"] = float(st.session_state["val_pH"])
    if st.session_state.get("n_pH") is None:
        st.session_state["n_pH"] = float(st.session_state["val_pH"])
    if st.session_state.get("s_Temperature") is None:
        st.session_state["s_Temperature"] = int(st.session_state["val_Temperature"])
    if st.session_state.get("n_Temperature") is None:
        st.session_state["n_Temperature"] = int(st.session_state["val_Temperature"])
    if st.session_state.get("s_Colour") is None:
        st.session_state["s_Colour"] = int(st.session_state["val_Colour"])
    if st.session_state.get("n_Colour") is None:
        st.session_state["n_Colour"] = int(st.session_state["val_Colour"])
    for bname, _, _ in BINARY_SPECS:
        if st.session_state.get(f"bin_{bname}") is None:
            st.session_state[f"bin_{bname}"] = int(st.session_state.get(f"val_{bname}", defaults[bname]))
    if "preset_choice" not in st.session_state and "saved_preset_choice" in st.session_state:
        st.session_state["preset_choice"] = st.session_state["saved_preset_choice"]
    if "active_prediction" not in st.session_state:
        _update_active_prediction()
    if "params_dirty" not in st.session_state:
        st.session_state["params_dirty"] = False


def _apply_preset(preset_vals: dict, preset_label: str | None) -> None:
    for k, v in preset_vals.items():
        st.session_state[f"val_{k}"] = v
    st.session_state["s_pH"] = float(preset_vals["pH"])
    st.session_state["n_pH"] = float(preset_vals["pH"])
    st.session_state["s_Temperature"] = int(preset_vals["Temperature"])
    st.session_state["n_Temperature"] = int(preset_vals["Temperature"])
    st.session_state["s_Colour"] = int(preset_vals["Colour"])
    st.session_state["n_Colour"] = int(preset_vals["Colour"])
    for bname, _, _ in BINARY_SPECS:
        st.session_state[f"bin_{bname}"] = int(preset_vals[bname])
    st.session_state["preset_choice"] = preset_label
    st.session_state["saved_preset_choice"] = preset_label
    _update_active_prediction([float(preset_vals[feat]) for feat in FEATURES])


def _on_reset_click() -> None:
    _apply_preset(PRESETS["Preset High"], "Preset High")


def _on_analyze_click() -> None:
    _update_active_prediction()


def _sync_from_slider(feat: str) -> None:
    val = st.session_state[f"s_{feat}"]
    st.session_state[f"val_{feat}"] = val
    st.session_state[f"n_{feat}"] = val
    st.session_state["preset_choice"] = None
    st.session_state["saved_preset_choice"] = None
    st.session_state["params_dirty"] = True


def _sync_from_number(feat: str) -> None:
    val = st.session_state[f"n_{feat}"]
    st.session_state[f"val_{feat}"] = val
    st.session_state[f"s_{feat}"] = val
    st.session_state["preset_choice"] = None
    st.session_state["saved_preset_choice"] = None
    st.session_state["params_dirty"] = True


def _sync_binary(bname: str) -> None:
    chosen = st.session_state.get(f"bin_{bname}")
    if chosen is None:
        st.session_state[f"bin_{bname}"] = int(st.session_state.get(f"val_{bname}", PRESETS["Preset High"][bname]))
        return
    st.session_state[f"val_{bname}"] = int(chosen)
    st.session_state["preset_choice"] = None
    st.session_state["saved_preset_choice"] = None
    st.session_state["params_dirty"] = True


def _on_preset_segment_change() -> None:
    choice = st.session_state.get("preset_choice")
    if choice in PRESETS:
        _apply_preset(PRESETS[choice], choice)
    elif st.session_state.get("saved_preset_choice") in PRESETS:
        st.session_state["preset_choice"] = st.session_state["saved_preset_choice"]


def _render_continuous_slider(feat: str, label: str, min_v, max_v, step, helper_left: str, helper_mid: str, helper_right: str, fmt: str) -> None:
    with st.container(border=True):
        c_lbl, c_num = st.columns([0.74, 0.26], gap="small", vertical_alignment="center")
        with c_lbl:
            st.markdown(f'<div class="mqc-slider-label">{label}</div>', unsafe_allow_html=True)
        with c_num:
            st.number_input(
                label,
                min_value=min_v,
                max_value=max_v,
                step=step,
                format=fmt,
                key=f"n_{feat}",
                on_change=_sync_from_number,
                args=(feat,),
                label_visibility="collapsed",
            )
        st.slider(
            label,
            min_value=min_v,
            max_value=max_v,
            step=step,
            key=f"s_{feat}",
            on_change=_sync_from_slider,
            args=(feat,),
            label_visibility="collapsed",
        )
        st.markdown(
            f'<div class="mqc-slider-helper"><span>{helper_left}</span><span>{helper_mid}</span><span>{helper_right}</span></div>',
            unsafe_allow_html=True,
        )


def _parse_classification_report(report_str: str) -> list[dict]:
    rows = []
    for raw_line in report_str.strip().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("precision"):
            continue
        m_acc = re.match(r"^accuracy\s+([0-9.]+)\s+(\d+)$", line)
        if m_acc:
            rows.append({"kelas": "Accuracy", "precision": "-", "recall": "-", "f1": m_acc.group(1), "support": m_acc.group(2), "highlight": True})
            continue
        m_row = re.match(r"^(.+?)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\d+)$", line)
        if m_row:
            name = m_row.group(1).strip()
            disp = {"macro avg": "Macro Avg", "weighted avg": "Weighted Avg"}.get(name.lower(), name.title())
            rows.append({
                "kelas": disp,
                "precision": m_row.group(2),
                "recall": m_row.group(3),
                "f1": m_row.group(4),
                "support": m_row.group(5),
                "highlight": False,
            })
    return rows


# =========================================================================
# 3. SIDEBAR NAVIGASI (Identik di semua halaman)
# =========================================================================
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Prediksi Sampel"

with st.sidebar:
    with st.container():
        render_sidebar_brand()
        nav_items = ["Prediksi Sampel", "Evaluasi MLP", "Info Dataset"]
        for item in nav_items:
            is_active = st.session_state["active_page"] == item
            if st.button(
                item,
                key=f"nav_{item}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["active_page"] = item
                st.rerun()

    with st.container():
        render_sidebar_footer(ASSETS / "milk_bottle.png")


@st.cache_data
def _cached_eval_loss_figure(height: int):
    return make_line_curve_figure(
        history_df["epoch"],
        history_df["loss"],
        line_color="#0284C7",
        fill_color="rgba(2, 132, 199, 0.16)",
        y_range=(0, 1.12),
        x_title="Epoch pelatihan",
        end_label=f"{metrics['train_loss']:.3f}",
        pill_bg="#FFFFFF",
        pill_border="#BAE6FD",
        pill_fg="#0369A1",
        callout_yshift=20,
        height=height,
    )


@st.cache_data
def _cached_eval_acc_figure(height: int):
    return make_line_curve_figure(
        history_df["epoch"],
        history_df["acc"],
        line_color="#059669",
        fill_color="rgba(5, 150, 105, 0.14)",
        y_range=(0.4, 1.05),
        x_title="Epoch (0 - 1000)",
        end_label=f"{metrics['train_accuracy']:.1%}",
        pill_bg="#FFFFFF",
        pill_border="#A7F3D0",
        pill_fg="#047857",
        callout_yshift=-22,
        height=height,
    )


@st.fragment
def _render_prediksi_interactive_fragment() -> None:
    _init_sample_state()
    col_left, col_right = st.columns([0.38, 0.62], gap="medium")

    with col_left:
        with st.container(border=True):
            st.markdown('<span class="mqc-step-badge">LANGKAH 1 &bull; SIMULASI BEBAS</span>', unsafe_allow_html=True)
            st.markdown('<h2 class="mqc-card-title">Parameter Fisik-Kimia Sampel (n = 7)</h2>', unsafe_allow_html=True)
            st.markdown('<p class="mqc-card-sub">Pilih preset cepat atau geser/ketik 7 parameter secara bebas</p>', unsafe_allow_html=True)

            p_col, r_col = st.columns([0.72, 0.28], gap="small", vertical_alignment="center")
            with p_col:
                st.segmented_control(
                    "Preset cepat",
                    options=list(PRESETS.keys()),
                    key="preset_choice",
                    on_change=_on_preset_segment_change,
                    label_visibility="collapsed",
                    width="stretch",
                )
            with r_col:
                st.button(
                    "Reset / Bebas",
                    key="btn_reset_bebas",
                    type="secondary",
                    width="stretch",
                    on_click=_on_reset_click,
                )

            _render_continuous_slider(
                "pH", "pH (Keasaman)", 3.0, 9.5, 0.1,
                "3.0 (Asam)", "Normal: 6.5-6.8", "9.5 (Basa)", "%.1f",
            )
            _render_continuous_slider(
                "Temperature", "Suhu (Temperature)", 34, 90, 1,
                "34 °C", "Aman: 34-45 °C", "90 °C (Panas)", "%d",
            )
            _render_continuous_slider(
                "Colour", "Warna (Colour)", 240, 255, 1,
                "240 (Kusam)", "Standar: 245-255", "255 (Putih)", "%d",
            )

            st.markdown(
                '<div style="font-size:12px;font-weight:700;color:#0F2942;margin:6px 0 2px 0;">Parameter Sensorik &amp; Fisik (Biner 0 / 1)</div>',
                unsafe_allow_html=True,
            )
            b_row1 = st.columns(2, gap="small")
            b_row2 = st.columns(2, gap="small")
            grid_slots = [b_row1[0], b_row1[1], b_row2[0], b_row2[1]]
            for slot, (bname, blabel, bfmt) in zip(grid_slots, BINARY_SPECS):
                with slot:
                    with st.container(border=True):
                        st.markdown(f'<div style="font-size:11.5px;font-weight:700;color:#0F2942;margin-bottom:4px;">{blabel}</div>', unsafe_allow_html=True)
                        st.segmented_control(
                            blabel,
                            options=[0, 1],
                            format_func=lambda v, m=bfmt: m[v],
                            key=f"bin_{bname}",
                            on_change=_sync_binary,
                            args=(bname,),
                            label_visibility="collapsed",
                            width="stretch",
                        )

            is_dirty = bool(st.session_state.get("params_dirty", False))
            strip_msg = (
                '<span class="mqc-norm-left" style="color:#0284C7;font-weight:700;">'
                '<span class="mqc-dot-blue"></span>Parameter berubah &bull; Klik Analisis Mutu Susu</span>'
                if is_dirty
                else '<span class="mqc-norm-left"><span class="mqc-dot-blue"></span>7/7 Parameter Valid</span>'
            )
            st.markdown(
                f'<div class="mqc-norm-strip">{strip_msg}'
                '<span class="mqc-norm-right">Min-Max [0, 1] &bull; Siap Uji</span>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.button(
                "Analisis Mutu Susu",
                key="btn_analisis_cta",
                type="primary",
                width="stretch",
                on_click=_on_analyze_click,
            )

    proba = st.session_state["active_prediction"]["proba"]

    with col_right:
        render_hero_output_card(proba, CLASSES)

        st.markdown(
            '<div class="mqc-section-divider">'
            '<span class="mqc-section-divider-text">RINGKASAN EVALUASI MODEL (STATIS &bull; 212 DATA UJI)</span>'
            '<span class="mqc-section-divider-line"></span>'
            '</div>',
            unsafe_allow_html=True,
        )

        test_acc = metrics["test"]["accuracy"]
        n_test = int(metrics["n_test"])
        n_correct = int(round(test_acc * n_test))
        n_err = n_test - n_correct

        k_cols = st.columns(3, gap="small")
        with k_cols[0]:
            render_kpi_card("Akurasi Data Uji", f"{test_acc:.1%}", f"{n_correct} / {n_test} sampel uji tepat", "#059669")
        with k_cols[1]:
            render_kpi_card("Error Ratio Uji", f"{1.0 - test_acc:.1%}", f"{n_err} salah klasifikasi", "#0F2942")
        with k_cols[2]:
            render_kpi_card("Final Loss Latih", f"{metrics['train_loss']:.3f}", f"lr = {CFG['lr']} • {CFG['epochs']} Epoch", "#0284C7")

        v_left, v_right = st.columns(2, gap="medium")
        with v_left:
            with st.container(border=True):
                st.markdown('<h3 class="mqc-card-title">Kurva Training Loss (Cross-Entropy)</h3>', unsafe_allow_html=True)
                st.markdown('<p class="mqc-card-sub">Konvergensi pelatihan aktual (1 - 1000 Epoch)</p>', unsafe_allow_html=True)
                st.plotly_chart(
                    _cached_eval_loss_figure(225),
                    key="pred_loss_chart",
                    width="stretch",
                    config={"displayModeBar": False},
                )

        with v_right:
            with st.container(border=True):
                st.markdown('<h3 class="mqc-card-title">Confusion Matrix (3x3)</h3>', unsafe_allow_html=True)
                st.markdown('<p class="mqc-card-sub">Aktual vs Prediksi pada 212 Data Uji</p>', unsafe_allow_html=True)
                render_confusion_matrix_html(metrics["confusion_matrix"], class_names=("Low", "Medium", "High"))


# =========================================================================
# 4. HALAMAN 1: PREDIKSI SAMPEL
# =========================================================================
def page_prediksi_sampel() -> None:
    _init_sample_state()
    render_page_header(
        "Klasifikasi Mutu Susu Segar",
        "Prediksi otomatis berbasis Multi-Layer Perceptron & Backpropagation",
        f"Model MLP 7-{CFG['hidden']}-3 • Siap Simulasi",
        dot_color="green",
    )
    _render_prediksi_interactive_fragment()


# =========================================================================
# 5. HALAMAN 2: EVALUASI MLP
# =========================================================================
@st.fragment
def _render_evaluasi_interactive_fragment() -> None:
    is_unseen = st.session_state["eval_mode"] == "Kombinasi belum pernah dilihat"
    sub_text = (
        "Uji generalisasi ketat pada profil kombinasi fitur unik (Group Split tanpa kebocoran duplikat)"
        if is_unseen
        else f"Konfigurasi terbaik berdasarkan Group CV F1: m = {CFG['hidden']} • lr = {CFG['lr']} • {CFG['epochs']} Epoch"
    )

    h_left, h_right = st.columns([0.56, 0.44], gap="medium", vertical_alignment="center")
    with h_left:
        st.markdown(
            f'<div><h1 class="mqc-page-title">Evaluasi Model MLP</h1>'
            f'<p class="mqc-page-subtitle">{sub_text}</p></div>',
            unsafe_allow_html=True,
        )
    with h_right:
        st.segmented_control(
            "Mode evaluasi",
            options=["Split 80:20 (per baris)", "Kombinasi belum pernah dilihat"],
            key="eval_mode",
            label_visibility="collapsed",
            width="stretch",
        )

    # Baris 1: 4 Kartu KPI dinamis (TANPA banner Catatan Audit)
    k_cols = st.columns(4, gap="small")
    if not is_unseen:
        n_test = int(metrics["n_test"])
        n_correct = int(round(metrics["test"]["accuracy"] * n_test))
        with k_cols[0]:
            render_kpi_card("Accuracy Uji", f"{metrics['test']['accuracy']:.1%}", f"{n_correct} / {n_test} sampel tepat • {n_test - n_correct} salah", "#059669")
        with k_cols[1]:
            render_kpi_card("Precision (Macro)", f"{metrics['test']['precision']:.1%}", "Low 100% • High 100% • Med 91.5%", "#0F2942")
        with k_cols[2]:
            render_kpi_card("Recall (Macro)", f"{metrics['test']['recall']:.1%}", "Med 100% • Low 98.8% • High 88.2%", "#0284C7")
        with k_cols[3]:
            render_kpi_card("F1-Score (Macro)", f"{metrics['test']['f1']:.1%}", f"Group CV Macro F1: {metrics['cv_f1']:.4f}", "#0F2942")
    else:
        gcv = metrics["group_cv"]
        gstd = metrics["group_cv_std"]
        with k_cols[0]:
            render_kpi_card("Accuracy Group CV", f"{gcv['accuracy']:.1%}", f"std ±{gstd['accuracy']:.1%}", "#059669")
        with k_cols[1]:
            render_kpi_card("Precision (Macro)", f"{gcv['precision']:.1%}", f"std ±{gstd['precision']:.1%}", "#0F2942")
        with k_cols[2]:
            render_kpi_card("Recall (Macro)", f"{gcv['recall']:.1%}", f"std ±{gstd['recall']:.1%}", "#0284C7")
        with k_cols[3]:
            render_kpi_card("F1-Score (Macro)", f"{gcv['f1']:.1%}", f"Baseline mayoritas: {metrics['majority_baseline']:.1%}", "#0F2942")

    # Baris 2: Confusion Matrix (40%) + Kurva Pelatihan 2 Panel (60%)
    r2_left, r2_right = st.columns([0.40, 0.60], gap="medium")
    with r2_left:
        with st.container(border=True):
            if not is_unseen:
                st.markdown('<h3 class="mqc-card-title">Confusion Matrix (Data Testing)</h3>', unsafe_allow_html=True)
                st.markdown('<p class="mqc-card-sub">Aktual vs Prediksi pada 212 data uji</p>', unsafe_allow_html=True)
                render_confusion_matrix_html(
                    metrics["confusion_matrix"],
                    class_names=("Low", "Medium", "High"),
                    footer_text="F1 per kelas: Low 0.994 • Medium 0.955 • High 0.938",
                )
            else:
                st.markdown('<h3 class="mqc-card-title">Confusion Matrix (Group CV)</h3>', unsafe_allow_html=True)
                st.markdown('<p class="mqc-card-sub">Akumulasi 5x5 fold pada profil unik (tanpa kebocoran duplikat)</p>', unsafe_allow_html=True)
                f1_low = group_cls_df.loc["Low", "f1"]
                f1_med = group_cls_df.loc["Medium", "f1"]
                f1_high = group_cls_df.loc["High", "f1"]
                render_confusion_matrix_html(
                    metrics["confusion_matrix_group"],
                    class_names=("Low", "Medium", "High"),
                    footer_text=f"Group CV F1 per kelas: Low {f1_low:.3f} • Medium {f1_med:.3f} • High {f1_high:.3f}",
                )

    with r2_right:
        with st.container(border=True):
            ch_l, ch_r = st.columns([0.65, 0.35], vertical_alignment="center")
            with ch_l:
                st.markdown(f'<h3 class="mqc-card-title">Kurva Pelatihan (0 - {CFG["epochs"]} Epoch)</h3>', unsafe_allow_html=True)
                st.markdown('<p class="mqc-card-sub">Loss Cross-Entropy dan Akurasi Training pada 847 sampel</p>', unsafe_allow_html=True)
            with ch_r:
                st.markdown(
                    '<div style="text-align:right;">'
                    '<span class="mqc-pill" style="background:#EFF8FF;border:1px solid #BAE6FD;color:#0369A1;">Softmax + Cross-Entropy</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )

            p_loss, p_acc = st.columns(2, gap="small")
            with p_loss:
                with st.container(border=True):
                    st.markdown('<div style="font-size:12px;font-weight:700;color:#0F2942;margin-bottom:2px;">Training Loss (Cross-Entropy)</div>', unsafe_allow_html=True)
                    st.plotly_chart(
                        _cached_eval_loss_figure(210),
                        key="eval_loss_chart",
                        width="stretch",
                        config={"displayModeBar": False},
                    )

            with p_acc:
                with st.container(border=True):
                    st.markdown('<div style="font-size:12px;font-weight:700;color:#0F2942;margin-bottom:2px;">Akurasi Training</div>', unsafe_allow_html=True)
                    st.plotly_chart(
                        _cached_eval_acc_figure(210),
                        key="eval_acc_chart",
                        width="stretch",
                        config={"displayModeBar": False},
                    )

    # Baris 3: Eksperimen 36 Konfigurasi (63%) + Pembanding Metode (37%)
    r3_left, r3_right = st.columns([0.63, 0.37], gap="medium")
    with r3_left:
        with st.container(border=True):
            eh_l, eh_r = st.columns([0.40, 0.60], gap="small", vertical_alignment="center")
            with eh_l:
                st.markdown('<h3 class="mqc-card-title">Eksperimen (36 Konfigurasi)</h3>', unsafe_allow_html=True)
                st.markdown('<p class="mqc-card-sub">Model dipilih dari F1 validasi (cv_f1_mean)</p>', unsafe_allow_html=True)
            with eh_r:
                st.segmented_control(
                    "Tab eksperimen",
                    options=["Top 5 Tabel", "Heatmap Group CV", "Classification Report"],
                    key="exp_tab",
                    label_visibility="collapsed",
                    width="stretch",
                )

            exp_sorted = exp_df.sort_values("cv_f1_mean", ascending=False).reset_index(drop=True)
            if st.session_state["exp_tab"] == "Top 5 Tabel":
                show_all = st.checkbox("Tampilkan seluruh 36 konfigurasi", value=False, key="show_all_36")
                render_top_experiments_table(exp_sorted if show_all else exp_sorted.head(5))
            elif st.session_state["exp_tab"] == "Heatmap Group CV":
                render_group_cv_heatmaps_html(exp_df)
            else:
                if not is_unseen:
                    report_rows = _parse_classification_report(metrics["classification_report"])
                else:
                    report_rows = [
                        {
                            "kelas": cls_name,
                            "precision": f"{group_cls_df.loc[cls_name, 'precision']:.4f}",
                            "recall": f"{group_cls_df.loc[cls_name, 'recall']:.4f}",
                            "f1": f"{group_cls_df.loc[cls_name, 'f1']:.4f}",
                            "support": str(int(metrics["n_total"])),
                            "highlight": False,
                        }
                        for cls_name in ["Low", "Medium", "High"]
                    ]
                    report_rows.append({
                        "kelas": "Macro Avg (Group CV)",
                        "precision": f"{metrics['group_cv']['precision']:.4f}",
                        "recall": f"{metrics['group_cv']['recall']:.4f}",
                        "f1": f"{metrics['group_cv']['f1']:.4f}",
                        "support": str(int(metrics["n_total"])),
                        "highlight": True,
                    })
                render_classification_report_html(report_rows)

    with r3_right:
        with st.container(border=True):
            st.markdown('<h3 class="mqc-card-title">Pembanding Metode</h3>', unsafe_allow_html=True)
            st.markdown('<p class="mqc-card-sub">Validasi keunggulan MLP dibanding baseline</p>', unsafe_allow_html=True)
            render_benchmark_cards_html(comp_df)


def page_evaluasi_mlp() -> None:
    if "eval_mode" not in st.session_state:
        st.session_state["eval_mode"] = "Split 80:20 (per baris)"
    if "exp_tab" not in st.session_state:
        st.session_state["exp_tab"] = "Top 5 Tabel"
    _render_evaluasi_interactive_fragment()


# =========================================================================
# 6. HALAMAN 3: INFO DATASET
# =========================================================================
@st.fragment
def _render_feature_means_card() -> None:
    with st.container(border=True):
        mh_l, mh_r = st.columns([0.62, 0.38], gap="small", vertical_alignment="center")
        with mh_l:
            feat_curr = st.session_state.get("ds_feat_select", FEATURES[0])
            unit_lbl = " (°C)" if feat_curr == "Temperature" else ""
            st.markdown('<h3 class="mqc-card-title">Rata-rata Fitur per Kelas</h3>', unsafe_allow_html=True)
            st.markdown(f'<p class="mqc-card-sub">Nilai rata-rata <strong style="color:#0369A1;">{feat_curr}{unit_lbl}</strong> antar kelas mutu</p>', unsafe_allow_html=True)
        with mh_r:
            feat_sel = st.selectbox(
                "Pilih fitur",
                options=FEATURES,
                index=0,
                key="ds_feat_select",
                label_visibility="collapsed",
            )
        means = df.groupby("Grade")[feat_sel].mean().reindex(CLASSES).values
        unit_sfx = " °C" if feat_sel == "Temperature" else ""
        fig_mean = make_bar_chart_figure(
            LABELS,
            [float(v) for v in means],
            ["#38BDF8", "#0284C7", "#0369A1"],
            [f"{v:.2f}{unit_sfx}" for v in means],
            y_max=max(float(max(means)) * 1.22, 1.0),
            height=242,
        )
        st.plotly_chart(fig_mean, key="ds_mean_chart", width="stretch", config={"displayModeBar": False})


@st.fragment
def _render_dataset_explorer_card() -> None:
    with st.container(border=True):
        th_l, th_r = st.columns([0.46, 0.54], gap="small", vertical_alignment="center")
        with th_l:
            st.markdown('<h3 class="mqc-card-title">Eksplorasi Struktur &amp; Statistik Dataset</h3>', unsafe_allow_html=True)
        with th_r:
            st.segmented_control(
                "Tab dataset",
                options=["Informasi Fitur", "Statistik Deskriptif", "Contoh Data"],
                key="ds_tab",
                label_visibility="collapsed",
                width="stretch",
            )

        if st.session_state["ds_tab"] == "Informasi Fitur":
            render_dataset_features_table_html(df, FEATURES)
        elif st.session_state["ds_tab"] == "Statistik Deskriptif":
            render_dataset_describe_table_html(df, FEATURES)
        else:
            render_dataset_samples_table_html(df, n_rows=10)


def page_info_dataset() -> None:
    if "ds_tab" not in st.session_state:
        st.session_state["ds_tab"] = "Informasi Fitur"

    render_page_header(
        "Informasi Dataset Susu Segar",
        "Milk Quality Prediction - Kaggle (cpluzshrijayan), milknew_augmented.csv",
        f"Sumber: milknew_augmented.csv • {int(df.isna().sum().sum())} Missing Value",
        dot_color="blue",
    )

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        render_kpi_card("Total Baris Sampel", f"{len(df):,}".replace(",", "."), f"Split 80/20: {metrics['n_train']} latih • {metrics['n_test']} uji", "#0F2942")
    with k2:
        render_kpi_card("Jumlah Fitur Input", f"{len(FEATURES)} Fitur", "3 numerik kontinu • 4 indikator biner", "#0284C7")
    with k3:
        render_kpi_card("Baris Duplikat", f"{metrics['n_dup']}", f"{metrics['n_unique']} profil kombinasi unik terdeteksi", "#0F2942")

    g_left, g_right = st.columns(2, gap="medium")
    counts = df["Grade"].value_counts().reindex(CLASSES)
    with g_left:
        with st.container(border=True):
            st.markdown('<h3 class="mqc-card-title">Distribusi Kelas Target</h3>', unsafe_allow_html=True)
            st.markdown(f'<p class="mqc-card-sub">Proporsi {len(df):,} sampel pada kolom Grade (Low • Medium • High)</p>'.replace(",", "."), unsafe_allow_html=True)
            c_vals = [int(v) for v in counts.values]
            c_lbls = [f"{v} ({v / len(df):.1%})" for v in c_vals]
            fig_dist = make_bar_chart_figure(
                LABELS,
                c_vals,
                ["#DC2626", "#D97706", "#059669"],
                c_lbls,
                y_max=max(c_vals) * 1.18,
                height=242,
            )
            st.plotly_chart(fig_dist, key="ds_dist_chart", width="stretch", config={"displayModeBar": False})

    with g_right:
        _render_feature_means_card()

    _render_dataset_explorer_card()


# =========================================================================
# 7. ROUTING HALAMAN AKTIF
# =========================================================================
PAGES = {
    "Prediksi Sampel": page_prediksi_sampel,
    "Evaluasi MLP": page_evaluasi_mlp,
    "Info Dataset": page_info_dataset,
}
PAGES[st.session_state["active_page"]]()
