"""Tema visual EcoVision AI (responsif). Nama class CSS sama dengan versi lama,
jadi HTML di app.py tidak perlu diubah."""

import streamlit as st

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Alata&family=Instrument+Sans:wght@400;500;600;700&family=Spline+Sans+Mono:wght@500;600&display=swap');

:root {
    --ink: #0B1F1A;
    --forest: #064E3B;
    --forest-2: #065F46;
    --emerald: #10B981;
    --mint: #6EE7B7;
    --lime: #D9F99D;
    --tint: #ECFDF5;
    --tint-border: #A7F3D0;
    --bg: #F4F8F6;
    --card: #FFFFFF;
    --line: #DDE7E2;
    --muted: #5B6B66;
    --radius-lg: 20px;
    --radius-md: 14px;
    --shadow: 0 1px 2px rgba(6,78,59,.05), 0 8px 24px -12px rgba(6,78,59,.18);
}

html, body, [class*="css"] { font-family: 'Instrument Sans', sans-serif; color: var(--ink); }

.stApp {
    background:
        radial-gradient(900px 400px at 100% -10%, rgba(16,185,129,.10), transparent 60%),
        radial-gradient(700px 360px at -10% 0%, rgba(217,249,157,.25), transparent 60%),
        var(--bg);
}

.block-container { padding-top: 2rem !important; padding-bottom: 3rem !important; max-width: 1280px; }

h1, h2, h3, .eco-headline { font-family: 'Alata', sans-serif !important; color: var(--ink); letter-spacing: -0.01em; }
.eco-mono { font-family: 'Spline Sans Mono', monospace; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FFFFFF 0%, #F1FAF6 100%);
    border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 6px; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 12px;
    padding: 10px 12px;
    transition: background .15s, border-color .15s;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background: var(--tint); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: var(--tint);
    border-color: var(--tint-border);
    font-weight: 600;
}

.eco-brand { display: flex; align-items: center; gap: 12px; margin-bottom: 16px; }
.eco-brand-icon {
    width: 44px; height: 44px; border-radius: 14px; flex-shrink: 0;
    background: linear-gradient(145deg, var(--emerald), var(--forest));
    color: #fff; display: flex; align-items: center; justify-content: center; font-size: 22px;
    box-shadow: 0 6px 14px -4px rgba(6,95,70,.45);
}
.eco-brand-title { font-family: 'Alata', sans-serif; font-size: 20px; line-height: 1.2; }
.eco-brand-sub { font-size: 13px; color: var(--muted); }

.eco-status-card {
    background: var(--card); border: 1px solid var(--line);
    border-radius: var(--radius-md); padding: 16px; margin-top: 12px;
}
.eco-status-header {
    display: flex; align-items: center; justify-content: space-between;
    padding-bottom: 8px; border-bottom: 1px dashed var(--line); margin-bottom: 8px;
}
.eco-status-dot {
    display: inline-block; width: 10px; height: 10px; border-radius: 9999px; margin-right: 6px;
    box-shadow: 0 0 0 4px rgba(16,185,129,.15);
}
.eco-status-row { display: flex; justify-content: space-between; gap: 8px; font-size: 13px; margin-bottom: 4px; }

/* ---------- Hero header ---------- */
.eco-page-header {
    position: relative; overflow: hidden;
    background: linear-gradient(120deg, var(--forest) 0%, #0A7A5A 100%);
    border-radius: var(--radius-lg);
    padding: 28px 32px; margin-bottom: 28px;
    box-shadow: 0 18px 40px -22px rgba(6,78,59,.7);
}
.eco-page-header::before {
    content: ""; position: absolute; right: -60px; top: -80px; width: 280px; height: 280px;
    border-radius: 50%; background: radial-gradient(circle, rgba(217,249,157,.35), transparent 65%);
}
.eco-page-header::after {
    content: ""; position: absolute; right: 70px; bottom: -110px; width: 220px; height: 220px;
    border-radius: 50%; border: 28px solid rgba(110,231,183,.12);
}
.eco-header-top {
    position: relative; z-index: 1; color: #FFFFFF;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
}
.eco-title { font-family: 'Alata', sans-serif; font-size: 34px; line-height: 1.15; margin: 0; color: #FFFFFF !important; }
.eco-pill-tag {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
    border-radius: 9999px; padding: 6px 14px; font-size: 12px; font-weight: 600; color: #ECFDF5;
    backdrop-filter: blur(6px);
}
.eco-subtitle { position: relative; z-index: 1; font-size: 15px; color: #D1FAE5; margin: 10px 0 0 0; max-width: 720px; line-height: 1.55; }

/* ---------- Cards ---------- */
.eco-card {
    background: var(--card); border: 1px solid var(--line); border-radius: var(--radius-lg);
    padding: 20px 24px; box-shadow: var(--shadow); margin-bottom: 16px; position: relative;
}
.eco-card::before {
    content: ""; position: absolute; left: 24px; top: -1px; width: 48px; height: 4px;
    border-radius: 0 0 4px 4px; background: var(--emerald);
}
.eco-card-header { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; margin-bottom: 14px; }
.eco-card-title { font-family: 'Alata', sans-serif; font-size: 20px; margin: 0; }
.eco-card-sub { font-size: 13px; color: var(--muted); margin: 2px 0 0 0; }
.eco-mono-badge {
    font-family: 'Spline Sans Mono', monospace; font-size: 12px; font-weight: 500;
    color: var(--forest-2); background: var(--tint); border: 1px solid var(--tint-border);
    padding: 4px 10px; border-radius: 8px; white-space: nowrap;
}

/* ---------- Hasil ---------- */
.eco-result-row {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    padding: 14px 16px; margin: 14px 0;
    background: linear-gradient(135deg, var(--tint), #FFFFFF);
    border: 1px solid var(--tint-border); border-radius: var(--radius-md);
}
.eco-badge-cat {
    display: inline-flex; align-items: center; gap: 6px;
    background: var(--forest-2); color: #fff;
    padding: 8px 16px; border-radius: 9999px; font-size: 14px; font-weight: 600;
}
.eco-badge-conf {
    display: inline-flex; align-items: center;
    background: var(--lime); border: 1px solid #BEF264; color: #365314;
    padding: 8px 16px; border-radius: 9999px;
    font-family: 'Spline Sans Mono', monospace; font-size: 14px; font-weight: 600;
}

.eco-prob-item { margin-bottom: 12px; }
.eco-prob-label-row { display: flex; justify-content: space-between; gap: 8px; font-size: 13px; margin-bottom: 5px; }
.eco-prob-track { width: 100%; height: 10px; background: #E8F0EC; border-radius: 9999px; overflow: hidden; }
.eco-prob-fill-primary {
    height: 100%; border-radius: 9999px;
    background: linear-gradient(90deg, var(--emerald), var(--mint));
    animation: eco-grow .8s cubic-bezier(.2,.8,.2,1) both;
    transform-origin: left center;
}
.eco-prob-fill-secondary { height: 100%; background: #C5D3CD; border-radius: 9999px; }
@keyframes eco-grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }

.eco-rec-box {
    background: var(--tint); border: 1px solid var(--tint-border); border-left: 5px solid var(--emerald);
    border-radius: var(--radius-md); padding: 16px; display: flex; align-items: flex-start; gap: 12px; margin-top: 14px;
}
.eco-rec-icon {
    width: 40px; height: 40px; border-radius: 12px; background: #fff; border: 1px solid var(--tint-border);
    display: flex; align-items: center; justify-content: center; font-size: 18px; flex-shrink: 0;
}
.eco-rec-title { font-size: 15px; font-weight: 600; color: var(--forest-2); margin: 0 0 4px 0; }
.eco-rec-text { font-size: 14px; color: #14532D; margin: 0; line-height: 1.55; }

/* ---------- KPI ---------- */
.eco-kpi-card {
    background: var(--card); border: 1px solid var(--line); border-radius: var(--radius-md);
    padding: 16px 20px; box-shadow: var(--shadow); border-top: 3px solid var(--emerald); height: 100%;
}
.eco-kpi-label { font-size: 13px; color: var(--muted); margin-bottom: 4px; }
.eco-kpi-value { font-family: 'Alata', sans-serif; font-size: 22px; word-break: break-word; }

/* ---------- Kontrol Streamlit ---------- */
div.stButton > button, div.stDownloadButton > button { border-radius: 12px; font-weight: 600; border: 1px solid var(--line); }
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, var(--forest-2), #0A8F68); border: none; color: #fff;
    padding: 0.7rem 1.25rem; box-shadow: 0 8px 18px -8px rgba(6,95,70,.7);
    transition: transform .15s, box-shadow .15s;
}
div.stButton > button[kind="primary"]:hover { transform: translateY(-1px); box-shadow: 0 12px 22px -8px rgba(6,95,70,.75); color: #fff; }
div.stButton > button[kind="secondary"]:hover { border-color: var(--emerald); color: var(--forest-2); background: var(--tint); }

[data-testid="stFileUploaderDropzone"] {
    background: var(--tint); border: 2px dashed var(--emerald); border-radius: var(--radius-md);
}
[data-testid="stImage"] img { border-radius: var(--radius-md); }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: var(--radius-md); overflow: hidden; }

button:focus-visible, [role="radio"]:focus-visible, input:focus-visible {
    outline: 3px solid var(--mint) !important; outline-offset: 2px;
}

/* ---------- Responsif ---------- */
@media (max-width: 1024px) {
    .block-container { padding-left: 1.5rem !important; padding-right: 1.5rem !important; }
    div[data-testid="stHorizontalBlock"] { flex-wrap: wrap; row-gap: 1rem; }
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"] { min-width: calc(50% - 1rem) !important; }
    .eco-title { font-size: 30px; }
}
@media (max-width: 640px) {
    .block-container { padding: 1rem 0.9rem 2.5rem !important; }
    .eco-page-header { padding: 20px 18px; border-radius: 16px; margin-bottom: 20px; }
    .eco-title { font-size: 24px; }
    .eco-subtitle { font-size: 14px; }
    .eco-card { padding: 16px 16px; border-radius: 16px; }
    .eco-card::before { left: 16px; }
    .eco-card-title { font-size: 18px; }
    .eco-result-row { flex-direction: column; align-items: stretch; text-align: center; }
    .eco-badge-cat, .eco-badge-conf { justify-content: center; }
    .eco-rec-box { padding: 14px; }
    .eco-kpi-value { font-size: 19px; }
    /* Kolom utama tersusun vertikal; baris contoh gambar jadi 2x2 */
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"] { min-width: 100% !important; }
    div[data-testid="stColumn"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
    div[data-testid="column"] div[data-testid="stHorizontalBlock"] > div[data-testid="column"] { min-width: calc(50% - 0.5rem) !important; }
}
@media (prefers-reduced-motion: reduce) {
    .eco-prob-fill-primary { animation: none; }
    div.stButton > button[kind="primary"] { transition: none; }
}


/* PERBAIKAN KONTRAS TULISAN */
h1, h2, h3, h4, h5, h6 {
    color: #173b32 !important;
}

p, label, span, li {
    color: #263b35;
}

/* Tulisan pada komponen Markdown */
.stMarkdown p,
.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3 {
    color: #263b35 !important;
}

/* Petunjuk upload gambar */
.stFileUploader,
.stFileUploader label,
.stFileUploader small,
.stFileUploader section,
.stFileUploader [data-testid="stFileUploaderDropzoneInstructions"] {
    color: #263b35 !important;
}

/* Teks keterangan dan caption */
.stCaption,
small {
    color: #52665f !important;
}

</style>
"""


def inject_custom_css() -> None:
    """Menyuntikkan CSS tema EcoVision AI."""
    st.markdown(THEME_CSS, unsafe_allow_html=True)
