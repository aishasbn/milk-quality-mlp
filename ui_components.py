"""Komponen visual UI HTML/SVG dan Plotly untuk Dashboard MilkQC (Fresh Dairy Blue)."""
import base64
import html
from pathlib import Path
import plotly.graph_objects as go
import streamlit as st

GRADE_THEMES = {
    "high": {
        "accent": "#059669",
        "dark": "#047857",
        "bg": "#ECFDF5",
        "grad": "linear-gradient(125deg, #FFFFFF 0%, #F8FDFB 60%, #ECFDF5 100%)",
        "border": "#A7F3D0",
        "badge": "HIGH - MUTU PRIMA",
        "target": "Target One-Hot: [0, 0, 1] - Kelas High",
        "rec": "Layak konsumsi prima - Arahkan ke jalur pasteurisasi &amp; produksi susu segar utama.",
    },
    "medium": {
        "accent": "#D97706",
        "dark": "#B45309",
        "bg": "#FFFBEB",
        "grad": "linear-gradient(125deg, #FFFFFF 0%, #FFFDF6 60%, #FFFBEB 100%)",
        "border": "#FDE68A",
        "badge": "MEDIUM - MUTU MENENGAH",
        "target": "Target One-Hot: [0, 1, 0] - Kelas Medium",
        "rec": "Layak untuk olahan turunan - Alokasikan ke produksi yogurt, keju, atau produk olahan susu lainnya.",
    },
    "low": {
        "accent": "#DC2626",
        "dark": "#B91C1C",
        "bg": "#FEF2F2",
        "grad": "linear-gradient(125deg, #FFFFFF 0%, #FFF9F9 60%, #FEF2F2 100%)",
        "border": "#FECACA",
        "badge": "LOW - TIDAK LAYAK",
        "target": "Target One-Hot: [1, 0, 0] - Kelas Low",
        "rec": "Tidak layak konsumsi langsung - Segera pisahkan atau tolak sampel demi menjaga keamanan pangan (food safety).",
    },
}


def load_css(css_path: Path) -> None:
    """Inject custom styles.css ke halaman Streamlit."""
    css = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render logo mark dan wordmark MilkQC di bagian atas sidebar."""
    st.markdown(
        '<div class="mqc-brand-wrap">'
        '<div class="mqc-brand-row">'
        '<div class="mqc-logo-mark"><div class="mqc-logo-drop"></div></div>'
        '<div class="mqc-brand-title">MilkQC</div>'
        '</div>'
        '<div class="mqc-brand-sub">Dairy Neural Quality Control</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_sidebar_footer(photo_path: Path) -> None:
    """Render kartu foto botol susu (atau fallback gradien) dan info arsitektur di bawah sidebar."""
    if photo_path.exists():
        b64 = base64.b64encode(photo_path.read_bytes()).decode("ascii")
        ext = photo_path.suffix.lstrip(".").lower() or "png"
        img_tag = f'<img src="data:image/{ext};base64,{b64}" alt="Sampel susu segar dalam botol kaca" />'
    else:
        img_tag = ""

    st.markdown(
        f'<div class="mqc-photo-card">{img_tag}'
        '<div class="mqc-photo-scrim"><div class="mqc-photo-caption">Fresh Milk QC &bull; MLP 7-7-3</div></div>'
        '</div>'
        '<div class="mqc-sidebar-meta">'
        '<div class="mqc-meta-line1">Aktivasi: Sigmoid + Softmax</div>'
        '<div class="mqc-meta-line2">847 Latih &bull; 212 Uji</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, pill_text: str, dot_color: str = "green") -> None:
    """Render header halaman ringkas dengan pill status di kanan."""
    dot_cls = "mqc-dot-green" if dot_color == "green" else "mqc-dot-blue"
    pill_html = (
        f'<div class="mqc-status-pill"><span class="{dot_cls}"></span>'
        f'<span>{html.escape(pill_text)}</span></div>'
        if pill_text else ""
    )
    st.markdown(
        '<div class="mqc-page-header">'
        f'<div><h1 class="mqc-page-title">{html.escape(title)}</h1>'
        f'<p class="mqc-page-subtitle">{html.escape(subtitle)}</p></div>'
        f'{pill_html}'
        '</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str, value_color: str = "#0F2942") -> None:
    """Render kartu KPI bersih tanpa sparkline sesuai skala Tier 2."""
    st.markdown(
        '<div class="mqc-kpi-card">'
        f'<div class="mqc-kpi-label">{html.escape(label)}</div>'
        f'<div class="mqc-kpi-val" style="color:{value_color};">{html.escape(value)}</div>'
        f'<div class="mqc-kpi-sub">{html.escape(subtext)}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_hero_output_card(proba, classes) -> None:
    """Render Hero Output Card elevated dengan Circular Confidence Ring SVG dan 3 bar Softmax."""
    best_idx = max(range(len(proba)), key=lambda i: float(proba[i]))
    best_key = str(classes[best_idx]).strip().lower()
    theme = GRADE_THEMES.get(best_key, GRADE_THEMES["high"])

    score = float(proba[best_idx])
    pct_display = int(round(score * 100))
    radius = 38
    circumference = 2 * 3.14159265 * radius
    offset = circumference * (1.0 - max(0.0, min(1.0, score)))

    ring_svg = (
        f'<svg width="94" height="94" viewBox="0 0 94 94" aria-label="Skor keyakinan {pct_display} persen">'
        f'<circle cx="47" cy="47" r="{radius}" fill="none" stroke="#DCE8F2" stroke-width="8.5" />'
        f'<circle cx="47" cy="47" r="{radius}" fill="none" stroke="{theme["accent"]}" stroke-width="8.5" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{offset:.2f}" '
        f'transform="rotate(-90 47 47)" />'
        f'<text x="47" y="45" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" '
        f'font-size="20" font-weight="800" fill="{theme["dark"]}">{pct_display}%</text>'
        f'<text x="47" y="60" text-anchor="middle" font-family="JetBrains Mono, monospace" '
        f'font-size="9.5" font-weight="700" fill="#475569">Skor: {score:.2f}</text>'
        '</svg>'
    )

    # Susun neuron C3 High -> C2 Medium -> C1 Low
    idx_map = {str(c).strip().lower(): i for i, c in enumerate(classes)}
    neurons = [
        ("C3 &bull; High [0,0,1]", idx_map.get("high", 2), "high"),
        ("C2 &bull; Medium [0,1,0]", idx_map.get("medium", 1), "medium"),
        ("C1 &bull; Low [1,0,0]", idx_map.get("low", 0), "low"),
    ]
    bars_html = []
    for title, idx, nkey in neurons:
        val = float(proba[idx])
        is_win = nkey == best_key
        row_bg = theme["bg"] if is_win else "#F6FAFD"
        row_br = theme["border"] if is_win else "#D8E7F0"
        bar_col = theme["accent"] if is_win else "#64748B"
        txt_col = theme["dark"] if is_win else "#64748B"
        lbl_col = "#0F2942" if is_win else "#526D85"
        lbl_wt = "700" if is_win else "500"
        width_pct = max(2.0, min(100.0, val * 100.0)) if val > 0 else 0.0
        tag = f'<span class="mqc-terpilih-tag" style="background:{theme["accent"]};">TERPILIH</span>' if is_win else ""

        bars_html.append(
            f'<div class="mqc-sig-row" style="background:{row_bg};border:1px solid {row_br};">'
            '<div class="mqc-sig-head">'
            f'<span class="mqc-sig-label-group" style="color:{lbl_col};font-weight:{lbl_wt};">{title}{tag}</span>'
            f'<span class="mono-num" style="font-size:12px;font-weight:{lbl_wt};color:{txt_col};">{val:.2f}</span>'
            '</div>'
            '<div class="mqc-sig-track">'
            f'<div class="mqc-sig-fill" style="width:{width_pct:.1f}%;background:{bar_col};"></div>'
            '</div>'
            '</div>'
        )

    hero_html = (
        f'<div class="mqc-hero-card" style="background:{theme["grad"]};border:1px solid {theme["border"]};">'
        f'<div class="mqc-hero-accent" style="background:{theme["accent"]};"></div>'
        '<div class="mqc-hero-body">'
        f'<div><span class="mqc-step-badge" style="background:{theme["bg"]};color:{theme["dark"]};border-color:{theme["border"]};">LANGKAH 2 &bull; OUTPUT PREDIKSI MLP</span></div>'
        '<div class="mqc-hero-panels">'
        '<div class="mqc-hero-left">'
        '<div class="mqc-hero-top">'
        '<div>'
        '<div class="mqc-eyebrow">HASIL KLASIFIKASI MUTU (OUTPUT MLP)</div>'
        f'<div class="mqc-grade-badge" style="background:{theme["bg"]};color:{theme["dark"]};border:1px solid {theme["border"]};">{theme["badge"]}</div>'
        f'<div class="mqc-target-onehot">{theme["target"]}</div>'
        '</div>'
        f'<div class="mqc-hero-ring" style="flex-shrink:0;">{ring_svg}</div>'
        '</div>'
        f'<div class="mqc-rec-box" style="background:{theme["bg"]};border:1px solid {theme["border"]};">'
        f'<div class="mqc-rec-title" style="color:{theme["dark"]};">Rekomendasi Pengolahan:</div>'
        f'<div class="mqc-rec-body">{theme["rec"]}</div>'
        '</div>'
        '</div>'
        '<div class="mqc-sig-wrap">'
        '<div>'
        '<div class="mqc-sig-title">Probabilitas Output Softmax (0.00 - 1.00)</div>'
        f'<div style="display:flex;flex-direction:column;gap:8px;margin-top:8px;">{"".join(bars_html)}</div>'
        '</div>'
        '<div class="mqc-sig-foot">Keputusan: argmax(C1, C2, C3) | Min-Max [0, 1]</div>'
        '</div>'
        '</div>'
        '</div>'
        '</div>'
    )
    st.markdown(hero_html, unsafe_allow_html=True)


def render_confusion_matrix_html(cm, class_names=("Low", "Medium", "High"), footer_text: str = "") -> None:
    """Render Confusion Matrix 3x3 rapi dengan 9 sel utuh ber-border sesuai desain Figma."""
    col_headers = "".join(f'<div class="mqc-cm-col-lbl">{html.escape(c)}</div>' for c in class_names)
    rows_html = []
    for r_idx, r_name in enumerate(class_names):
        rows_html.append(f'<div class="mqc-cm-row-lbl">{html.escape(r_name)}</div>')
        for c_idx in range(3):
            val = int(cm[r_idx][c_idx])
            if r_idx == c_idx:
                rows_html.append(f'<div class="mqc-cm-cell mqc-cm-diag">{val}</div>')
            else:
                txt_col = "#94A3B8" if val == 0 else "#334155"
                rows_html.append(f'<div class="mqc-cm-cell mqc-cm-off" style="color:{txt_col};">{val}</div>')

    foot_html = (
        f'<div style="font-size:11px;font-weight:600;color:#475569;margin-top:10px;">{html.escape(footer_text)}</div>'
        if footer_text else ""
    )
    st.markdown(
        '<div class="mqc-cm-wrap">'
        '<div class="mqc-cm-pred-hdr">PREDIKSI MODEL</div>'
        '<div class="mqc-cm-grid">'
        '<div style="font-size:9.5px;font-weight:700;color:#64748B;text-align:right;padding-right:6px;">AKTUAL</div>'
        f'{col_headers}'
        f'{"".join(rows_html)}'
        '</div>'
        f'{foot_html}'
        '</div>',
        unsafe_allow_html=True,
    )


def make_line_curve_figure(
    x_vals,
    y_vals,
    line_color: str = "#0284C7",
    fill_color: str = "rgba(2, 132, 199, 0.16)",
    y_range=None,
    x_title: str = "Epoch pelatihan",
    end_label: str = "",
    pill_bg: str = "#E0F2FE",
    pill_border: str = "#BAE6FD",
    pill_fg: str = "#0369A1",
    callout_yshift: int = 18,
    height: int = 235,
) -> go.Figure:
    """Buat grafik kurva pelatihan Plotly dengan garis L bersih dan callout titik akhir."""
    x_list = list(x_vals)
    y_list = list(y_vals)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_list,
            y=y_list,
            mode="lines",
            line=dict(color=line_color, width=2.8, shape="spline"),
            fill="tozeroy" if y_range is None or y_range[0] == 0 else None,
            fillcolor=fill_color,
            hovertemplate="Epoch %{x}: %{y:.4f}<extra></extra>",
        )
    )
    if y_range is not None and y_range[0] > 0:
        fig.add_trace(
            go.Scatter(
                x=[x_list[0], *x_list, x_list[-1]],
                y=[y_range[0], *y_list, y_range[0]],
                mode="none",
                fill="toself",
                fillcolor=fill_color,
                hoverinfo="skip",
                showlegend=False,
            )
        )
        # Keep spline line on top
        fig.data = fig.data[::-1]

    last_x = x_list[-1]
    last_y = float(y_list[-1])
    fig.add_trace(
        go.Scatter(
            x=[last_x],
            y=[last_y],
            mode="markers",
            marker=dict(size=9, color=line_color, line=dict(color="#FFFFFF", width=2)),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    annotations = []
    if end_label:
        annotations.append(
            dict(
                x=last_x,
                y=last_y,
                text=f"<b>{end_label}</b>",
                showarrow=False,
                xanchor="right",
                xshift=-6,
                yshift=callout_yshift,
                font=dict(family="JetBrains Mono, monospace", size=11, color=pill_fg),
                bgcolor="#FFFFFF",
                bordercolor=pill_border,
                borderwidth=1.2,
                borderpad=4,
            )
        )

    fig.update_layout(
        height=height,
        margin=dict(l=42, r=14, t=14, b=38),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        annotations=annotations,
        font=dict(family="JetBrains Mono, Plus Jakarta Sans, sans-serif", size=11, color="#475569"),
        xaxis=dict(
            title=dict(text=x_title, font=dict(family="Plus Jakarta Sans, sans-serif", size=11.5, color="#475569"), standoff=6),
            tickfont=dict(family="JetBrains Mono, sans-serif", size=11, color="#475569"),
            showgrid=False,
            linecolor="#CBD5E1",
            linewidth=1,
            zeroline=False,
        ),
        yaxis=dict(
            range=list(y_range) if y_range else None,
            tickfont=dict(family="JetBrains Mono, sans-serif", size=11, color="#475569"),
            gridcolor="#E2E8F0",
            gridwidth=1,
            linecolor="#CBD5E1",
            linewidth=1,
            zeroline=False,
        ),
    )
    return fig


def make_bar_chart_figure(labels, values, colors, text_labels, y_max: float, height: int = 235) -> go.Figure:
    """Buat grafik batang vertikal Plotly bergaya Figma dengan sudut atas membulat."""
    fig = go.Figure(
        go.Bar(
            x=list(labels),
            y=list(values),
            width=0.46,
            marker=dict(color=list(colors), cornerradius=8),
            text=list(text_labels),
            textposition="outside",
            textfont=dict(family="JetBrains Mono, sans-serif", size=11, color="#0F2942"),
            hovertemplate="%{x}: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        height=height,
        margin=dict(l=34, r=14, t=22, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        font=dict(family="Plus Jakarta Sans, sans-serif", size=11, color="#0F2942"),
        xaxis=dict(showgrid=False, linecolor="#CBD5E1", linewidth=1),
        yaxis=dict(range=[0, y_max], gridcolor="#E2E8F0", gridwidth=1, linecolor="#CBD5E1", linewidth=1, zeroline=False),
    )
    return fig


def render_top_experiments_table(df_top) -> None:
    """Render tabel eksperimen (Top 5 atau seluruh 36) bergaya Figma dengan highlight baris #1."""
    rows_html = []
    for idx, row in enumerate(df_top.itertuples(index=False)):
        is_best = idx == 0
        tr_cls = ' class="mqc-row-best"' if is_best else ""
        acc_col = "#059669" if is_best else "#0F2942"
        cv_col = "#0369A1" if is_best else "#0F2942"
        rank_html = (
            '<span class="mqc-pill" style="background:#0284C7;color:#FFFFFF;">Terbaik</span>'
            if is_best
            else f'<span class="mono-num" style="color:#64748B;">#{idx + 1}</span>'
        )
        rows_html.append(
            f"<tr{tr_cls}>"
            f'<td class="mono-num">{int(row.hidden)}</td>'
            f'<td class="mono-num" style="text-align:right;">{row.learning_rate:g}</td>'
            f'<td class="mono-num" style="text-align:right;">{int(row.epoch)}</td>'
            f'<td class="mono-num" style="text-align:right;color:{cv_col};font-weight:700;">{row.cv_f1_mean:.4f}</td>'
            f'<td class="mono-num" style="text-align:right;">{row.train_loss:.4f}</td>'
            f'<td class="mono-num" style="text-align:right;color:{acc_col};font-weight:700;">{row.test_accuracy:.1%}</td>'
            f'<td class="mono-num" style="text-align:right;">{row.test_f1:.4f}</td>'
            f'<td style="text-align:right;">{rank_html}</td>'
            "</tr>"
        )

    st.markdown(
        '<div class="mqc-table-wrap"><table class="mqc-table">'
        "<thead><tr>"
        '<th style="text-align:left;">Hidden</th>'
        '<th style="text-align:right;">LR</th>'
        '<th style="text-align:right;">Epoch</th>'
        '<th style="text-align:right;">CV F1</th>'
        '<th style="text-align:right;">Train Loss</th>'
        '<th style="text-align:right;">Test Acc</th>'
        '<th style="text-align:right;">Test F1</th>'
        '<th style="text-align:right;">Rank</th>'
        "</tr></thead>"
        f'<tbody>{"".join(rows_html)}</tbody>'
        "</table></div>",
        unsafe_allow_html=True,
    )


def _heat_color(v: float) -> str:
    """Interpolasi skala warna Dairy Blue lembut ke biru tua pekat."""
    t = max(0.0, min(1.0, (v - 0.20) / 0.62))
    if t < 0.5:
        k = t / 0.5
        r = int(round((0.902 + (0.490 - 0.902) * k) * 255))
        g = int(round((0.957 + (0.827 - 0.957) * k) * 255))
        b = int(round((0.980 + (0.988 - 0.980) * k) * 255))
    else:
        k = (t - 0.5) / 0.5
        r = int(round((0.490 + (0.012 - 0.490) * k) * 255))
        g = int(round((0.827 + (0.412 - 0.827) * k) * 255))
        b = int(round((0.988 + (0.631 - 0.988) * k) * 255))
    return f"rgb({r},{g},{b})"


def render_group_cv_heatmaps_html(df_exp) -> None:
    """Render 3 mini-heatmap (100, 300, 1000 Epoch) dari experiment_results.csv."""
    best_score = float(df_exp["cv_f1_mean"].max())
    epochs = [100, 300, 1000]
    hiddens = [5, 7, 10, 14]
    lrs = [0.01, 0.1, 0.5]

    panels = []
    for ep in epochs:
        sub = df_exp[df_exp["epoch"] == ep]
        cells = ['<div style="font-size:9.5px;font-weight:700;color:#64748B;">m</div>']
        for lr in lrs:
            cells.append(f'<div style="text-align:center;font-size:9.5px;font-weight:700;color:#334155;">{lr:g}</div>')
        for h in hiddens:
            cells.append(f'<div style="font-size:10px;font-weight:700;color:#334155;">{h}</div>')
            for lr in lrs:
                match = sub[(sub["hidden"] == h) & (sub["learning_rate"] == lr)]
                val = float(match["cv_f1_mean"].iloc[0]) if not match.empty else 0.0
                is_peak = abs(val - best_score) < 1e-4
                bg = _heat_color(val)
                fg = "#FFFFFF" if val >= 0.60 else "#0F2942"
                border = "2px solid #F59E0B" if is_peak else "1px solid rgba(255,255,255,0.5)"
                cells.append(
                    f'<div class="mqc-hm-cell" style="background:{bg};color:{fg};border:{border};">{val:.3f}</div>'
                )
        panels.append(
            '<div style="background:#F8FAFC;border:1px solid #DCE8F2;border-radius:10px;padding:10px;">'
            f'<div style="font-size:12px;font-weight:700;color:#0F2942;margin-bottom:6px;">{ep} Epoch</div>'
            f'<div class="mqc-hm-grid">{"".join(cells)}</div>'
            '</div>'
        )

    st.markdown(
        f'<div class="mqc-hm-wrap" style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;">{"".join(panels)}</div>',
        unsafe_allow_html=True,
    )


def render_classification_report_html(report_rows) -> None:
    """Render Classification Report rapi dengan badge kelas semantik."""
    badge_styles = {
        "Low": ("#FEF2F2", "#FECACA", "#B91C1C"),
        "Medium": ("#FFFBEB", "#FDE68A", "#B45309"),
        "High": ("#ECFDF5", "#A7F3D0", "#047857"),
    }
    trs = []
    for row in report_rows:
        name = row["kelas"]
        if name in badge_styles:
            bg, br, fg = badge_styles[name]
            cls_html = f'<span class="mqc-pill" style="background:{bg};border:1px solid {br};color:{fg};">{name}</span>'
        else:
            cls_html = f'<span style="font-weight:700;">{html.escape(name)}</span>'
        tr_cls = ' class="mqc-row-best"' if row.get("highlight") else ""
        trs.append(
            f"<tr{tr_cls}>"
            f"<td>{cls_html}</td>"
            f'<td class="mono-num" style="text-align:right;">{row["precision"]}</td>'
            f'<td class="mono-num" style="text-align:right;">{row["recall"]}</td>'
            f'<td class="mono-num" style="text-align:right;font-weight:700;">{row["f1"]}</td>'
            f'<td class="mono-num" style="text-align:right;">{row["support"]}</td>'
            "</tr>"
        )

    st.markdown(
        '<div class="mqc-table-wrap"><table class="mqc-table">'
        "<thead><tr>"
        '<th style="text-align:left;">Kelas</th>'
        '<th style="text-align:right;">Precision</th>'
        '<th style="text-align:right;">Recall</th>'
        '<th style="text-align:right;">F1-Score</th>'
        '<th style="text-align:right;">Support</th>'
        "</tr></thead>"
        f'<tbody>{"".join(trs)}</tbody>'
        "</table></div>",
        unsafe_allow_html=True,
    )


def render_benchmark_cards_html(df_comp) -> None:
    """Render kartu pembanding metode bertumpuk dari results/model_comparison.csv."""
    cards = []
    single_acc = None
    best_acc = None
    for idx, row in enumerate(df_comp.itertuples(index=False)):
        is_best = idx == 0
        if is_best:
            best_acc = float(row.accuracy)
        if "single" in str(row.model).lower():
            single_acc = float(row.accuracy)

        bg = "#EFF8FF" if is_best else "#F8FAFC"
        br = "1.5px solid #7DD3FC" if is_best else "1px solid #E2E8F0"
        badge = '<span class="mqc-pill" style="background:#0284C7;color:#FFFFFF;">Terpilih</span>' if is_best else ""
        acc_col = "#059669" if is_best else "#0F2942"
        cv_col = "#0369A1" if is_best else "#0F2942"

        cards.append(
            f'<div class="mqc-bench-card" style="background:{bg};border:{br};">'
            '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:8px;">'
            f'<span style="font-size:12.5px;font-weight:700;color:#0F2942;">{html.escape(str(row.model))}</span>{badge}'
            '</div>'
            '<div class="mqc-bench-metrics">'
            f'<div><span style="color:#64748B;">CV F1 </span><strong class="mqc-bench-num" style="color:{cv_col};">{row.cv_macro_f1:.4f}</strong></div>'
            f'<div style="text-align:center;"><span style="color:#64748B;">Acc </span><strong class="mqc-bench-num" style="color:{acc_col};">{row.accuracy:.1%}</strong></div>'
            f'<div style="text-align:right;"><span style="color:#64748B;">F1 </span><strong class="mqc-bench-num" style="color:#0F2942;">{row.f1:.4f}</strong></div>'
            '</div>'
            '</div>'
        )

    diff_txt = (
        f"MLP dengan hidden layer mengungguli Single-layer sebesar +{(best_acc - single_acc):.1%} akurasi uji."
        if best_acc is not None and single_acc is not None
        else "MLP Softmax + CCE mencatat akurasi dan Group CV F1 tertinggi."
    )
    cards.append(
        '<div style="background:#EFF8FF;border:1px solid #BAE6FD;border-radius:8px;padding:8px 12px;'
        f'font-size:11px;font-weight:600;color:#0369A1;">{html.escape(diff_txt)}</div>'
    )
    st.markdown("".join(cards), unsafe_allow_html=True)


def render_dataset_features_table_html(df, features) -> None:
    """Render tabel ringkas 7 fitur dataset dari DataFrame aktual."""
    meta = {
        "pH": ("Tingkat keasaman", True),
        "Temperature": ("Suhu susu (°C)", True),
        "Taste": ("Penilaian rasa", False),
        "Odor": ("Penilaian aroma", False),
        "Fat": ("Indikator lemak", False),
        "Turbidity": ("Indikator kekeruhan", False),
        "Colour": ("Nilai warna", True),
    }
    rows = []
    for feat in features:
        desc, is_num = meta.get(feat, ("Fitur input", True))
        disp_name = feat
        col_series = df[feat]
        fmin, fmax, fmean = float(col_series.min()), float(col_series.max()), float(col_series.mean())
        rng = f"{fmin:.1f} - {fmax:.1f}" if feat == "pH" else f"{int(round(fmin))} - {int(round(fmax))}"
        badge = (
            '<span class="mqc-pill" style="background:#E0F2FE;border:1px solid #BAE6FD;color:#0369A1;">Numerik</span>'
            if is_num
            else '<span class="mqc-pill" style="background:#F1F5F9;border:1px solid #CBD5E1;color:#334155;">Biner (0/1)</span>'
        )
        rows.append(
            "<tr>"
            f'<td class="mono-num">{html.escape(disp_name)}</td>'
            f"<td>{html.escape(desc)}</td>"
            f'<td style="text-align:center;">{badge}</td>'
            f'<td class="mono-num">{rng}</td>'
            f'<td class="mono-num" style="text-align:right;font-weight:700;color:#0F2942;">{fmean:.2f}</td>'
            "</tr>"
        )

    st.markdown(
        '<div class="mqc-table-wrap"><table class="mqc-table">'
        "<thead><tr>"
        '<th style="text-align:left;">Fitur</th>'
        '<th style="text-align:left;">Keterangan</th>'
        '<th style="text-align:center;">Jenis</th>'
        '<th style="text-align:left;">Rentang (Min - Max)</th>'
        '<th style="text-align:right;">Rata-rata (Mean)</th>'
        "</tr></thead>"
        f'<tbody>{"".join(rows)}</tbody>'
        "</table></div>",
        unsafe_allow_html=True,
    )


def render_dataset_describe_table_html(df, features) -> None:
    """Render tabel statistik deskriptif 7 fitur dengan angka tabular-nums."""
    desc = df[features].describe().T
    rows = []
    for feat, r in desc.iterrows():
        disp = str(feat)
        is_int_bounds = feat != "pH"
        fmt_b = (lambda v: f"{v:.0f}") if is_int_bounds else (lambda v: f"{v:.1f}")
        rows.append(
            "<tr>"
            f'<td class="mono-num">{html.escape(str(disp))}</td>'
            f'<td class="mono-num" style="text-align:right;">{int(r["count"])}</td>'
            f'<td class="mono-num" style="text-align:right;font-weight:700;color:#0369A1;">{r["mean"]:.2f}</td>'
            f'<td class="mono-num" style="text-align:right;">{r["std"]:.2f}</td>'
            f'<td class="mono-num" style="text-align:right;">{fmt_b(r["min"])}</td>'
            f'<td class="mono-num" style="text-align:right;">{fmt_b(r["25%"])}</td>'
            f'<td class="mono-num" style="text-align:right;">{fmt_b(r["50%"])}</td>'
            f'<td class="mono-num" style="text-align:right;">{fmt_b(r["75%"])}</td>'
            f'<td class="mono-num" style="text-align:right;">{fmt_b(r["max"])}</td>'
            "</tr>"
        )
    st.markdown(
        '<div class="mqc-table-wrap"><table class="mqc-table">'
        "<thead><tr>"
        '<th style="text-align:left;">Fitur</th>'
        '<th style="text-align:right;">Count</th>'
        '<th style="text-align:right;">Mean</th>'
        '<th style="text-align:right;">Std</th>'
        '<th style="text-align:right;">Min</th>'
        '<th style="text-align:right;">25%</th>'
        '<th style="text-align:right;">50%</th>'
        '<th style="text-align:right;">75%</th>'
        '<th style="text-align:right;">Max</th>'
        "</tr></thead>"
        f'<tbody>{"".join(rows)}</tbody>'
        "</table></div>",
        unsafe_allow_html=True,
    )


def render_dataset_samples_table_html(df, n_rows: int = 10) -> None:
    """Render contoh baris dataset aktual dengan badge Grade semantik."""
    grade_badges = {
        "high": ("#ECFDF5", "#A7F3D0", "#047857", "High"),
        "medium": ("#FFFBEB", "#FDE68A", "#B45309", "Medium"),
        "low": ("#FEF2F2", "#FECACA", "#B91C1C", "Low"),
    }
    rows = []
    for idx, r in df.head(n_rows).iterrows():
        g_key = str(r["Grade"]).strip().lower()
        bg, br, fg, g_lbl = grade_badges.get(g_key, ("#F1F5F9", "#CBD5E1", "#334155", g_key.title()))
        g_pill = f'<span class="mqc-pill" style="background:{bg};border:1px solid {br};color:{fg};">{g_lbl}</span>'
        rows.append(
            "<tr>"
            f'<td class="mono-num">{idx}</td>'
            f'<td class="mono-num" style="text-align:right;">{r["pH"]:.1f}</td>'
            f'<td class="mono-num" style="text-align:right;">{int(r["Temperature"])}</td>'
            f'<td class="mono-num" style="text-align:right;">{int(r["Taste"])}</td>'
            f'<td class="mono-num" style="text-align:right;">{int(r["Odor"])}</td>'
            f'<td class="mono-num" style="text-align:right;">{int(r["Fat"])}</td>'
            f'<td class="mono-num" style="text-align:right;">{int(r["Turbidity"])}</td>'
            f'<td class="mono-num" style="text-align:right;">{int(r["Colour"])}</td>'
            f'<td style="text-align:center;">{g_pill}</td>'
            "</tr>"
        )
    st.markdown(
        '<div class="mqc-table-wrap"><table class="mqc-table">'
        "<thead><tr>"
        '<th style="text-align:left;">#</th>'
        '<th style="text-align:right;">pH</th>'
        '<th style="text-align:right;">Temperature</th>'
        '<th style="text-align:right;">Taste</th>'
        '<th style="text-align:right;">Odor</th>'
        '<th style="text-align:right;">Fat</th>'
        '<th style="text-align:right;">Turbidity</th>'
        '<th style="text-align:right;">Colour</th>'
        '<th style="text-align:center;">Grade</th>'
        "</tr></thead>"
        f'<tbody>{"".join(rows)}</tbody>'
        "</table></div>",
        unsafe_allow_html=True,
    )
