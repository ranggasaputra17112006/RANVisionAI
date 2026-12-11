"""EcoVision AI — Sistem Klasifikasi Jenis Sampah Berbasis Deep Learning (Self-Contained)."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import streamlit as st

from eco_theme import inject_custom_css

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "waste_classifier.keras"
CLASS_PATH = BASE_DIR / "model" / "class_names.json"
ASSETS_METRICS_DIR = BASE_DIR / "assets" / "metrics"
ASSETS_SAMPLES_DIR = BASE_DIR / "assets" / "samples"
IMG_SIZE = (224, 224)

DEFAULT_LABELS = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

WASTE_CATEGORIES = {
    "cardboard": {
        "display_name": "Kardus",
        "description": "Sampah kardus atau karton yang dapat didaur ulang.",
        "bin_color": "Biru",
        "badge_bg": "#DBEAFE",
        "badge_text": "#1E40AF",
        "tip": (
            "Lipat kardus hingga pipih, lepas selotip atau label plastik bila ada, "
            "lalu buang ke tempat sampah kertas warna biru dalam kondisi kering."
        ),
    },
    "glass": {
        "display_name": "Kaca",
        "description": "Sampah kaca seperti botol dan wadah kaca.",
        "bin_color": "Toska / Kuning",
        "badge_bg": "#CFFAFE",
        "badge_text": "#155E75",
        "tip": (
            "Bilas botol kaca dan pisahkan tutupnya. Jika pecah, bungkus rapat "
            "dengan kertas tebal sebelum dibuang agar aman bagi petugas kebersihan."
        ),
    },
    "metal": {
        "display_name": "Logam",
        "description": "Sampah logam seperti kaleng dan benda berbahan logam.",
        "bin_color": "Abu-abu / Kuning",
        "badge_bg": "#E2E8F0",
        "badge_text": "#334155",
        "tip": (
            "Kosongkan dan bilas sisa minuman atau makanan di dalam kaleng, "
            "lalu serahkan ke bank sampah atau tempat sampah daur ulang."
        ),
    },
    "paper": {
        "display_name": "Kertas",
        "description": "Sampah kertas seperti koran, buku, dan kertas bekas.",
        "bin_color": "Biru",
        "badge_bg": "#DBEAFE",
        "badge_text": "#1E40AF",
        "tip": (
            "Pastikan kertas tidak berminyak atau basah, lalu kumpulkan ke tempat "
            "sampah kertas warna biru atau serahkan ke bank sampah."
        ),
    },
    "plastic": {
        "display_name": "Plastik",
        "description": "Sampah plastik seperti botol dan kemasan plastik.",
        "bin_color": "Kuning",
        "badge_bg": "#FEF3C7",
        "badge_text": "#92400E",
        "tip": (
            "Bilas botol atau kemasan plastik dari sisa isi, remukkan untuk "
            "menghemat ruang, dan masukkan ke tempat sampah daur ulang warna kuning."
        ),
    },
    "trash": {
        "display_name": "Sampah lainnya",
        "description": "Sampah lainnya yang termasuk dalam kategori trash pada dataset.",
        "bin_color": "Abu-abu / Merah",
        "badge_bg": "#FEE2E2",
        "badge_text": "#991B1B",
        "tip": (
            "Sampah ini sulit didaur ulang. Masukkan ke tempat sampah residu "
            "untuk dibawa ke TPA, atau pisahkan jika mengandung bahan B3."
        ),
    },
}

st.set_page_config(
    page_title="RanVision AI — Sistem Klasifikasi Sampah Cerdas",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_category_info(label: str) -> dict[str, str]:
    """Mengembalikan info tampilan, deskripsi, dan rekomendasi untuk label kelas tertentu."""
    key = label.strip().lower()
    if key in WASTE_CATEGORIES:
        return WASTE_CATEGORIES[key]
    return {
        "display_name": label.title(),
        "description": "Informasi kategori belum tersedia.",
        "bin_color": "Umum",
        "badge_bg": "#ECFDF5",
        "badge_text": "#065F46",
        "tip": "Pastikan sampah dalam kondisi bersih dan pilah sesuai kategori daur ulang setempat.",
    }


def find_model_path() -> Path | None:
    """Mencari model utama di model/waste_classifier.keras."""
    if MODEL_PATH.exists():
        return MODEL_PATH
    model_dir = BASE_DIR / "model"
    if model_dir.exists():
        for ext in ("*.keras", "*.h5"):
            matches = sorted(model_dir.glob(ext))
            if matches:
                return matches[0]
    return None


@st.cache_data
def load_class_names() -> list[str]:
    """Memuat daftar kelas dari model/class_names.json."""
    if CLASS_PATH.exists():
        with CLASS_PATH.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, list) and data:
            return [str(x) for x in data]
        if isinstance(data, dict) and data:
            if all(str(k).isdigit() for k in data.keys()):
                return [str(v) for _, v in sorted(data.items(), key=lambda x: int(x[0]))]
            return [str(k) for k, _ in sorted(data.items(), key=lambda x: int(x[1]))]
    return DEFAULT_LABELS


@st.cache_resource
def load_ai_model(model_path_str: str) -> Any:
    """Memuat model TensorFlow/Keras dengan cache."""
    import tensorflow as tf

    return tf.keras.models.load_model(model_path_str)


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Preprocessing sesuai pipeline training kelompok (224x224, float32, batch dim)."""
    resized_image = image.convert("RGB").resize(IMG_SIZE)
    image_array = np.array(resized_image, dtype=np.float32)
    return np.expand_dims(image_array, axis=0)


def _generate_demo_probabilities(
    image: Image.Image, labels: list[str], demo_hint: str | None
) -> np.ndarray:
    """Menghasilkan probabilitas simulasi realistis saat file model belum tersedia."""
    preset_map = {
        "plastic": {"plastic": 0.964, "paper": 0.021, "metal": 0.010, "cardboard": 0.003},
        "cardboard": {"cardboard": 0.948, "paper": 0.027, "plastic": 0.016, "metal": 0.009},
        "paper": {"paper": 0.956, "cardboard": 0.025, "plastic": 0.011, "trash": 0.008},
        "metal": {"metal": 0.951, "glass": 0.022, "plastic": 0.018, "cardboard": 0.009},
    }
    probs = np.full(len(labels), 0.001, dtype=float)
    if demo_hint and demo_hint in preset_map:
        mapping = preset_map[demo_hint]
        for i, lbl in enumerate(labels):
            if lbl in mapping:
                probs[i] = mapping[lbl]
    else:
        arr = np.asarray(image.convert("RGB").resize((32, 32)), dtype=float)
        seed = int(arr.mean() * 100) % len(labels)
        probs[seed] = 0.912
        probs[(seed + 1) % len(labels)] = 0.052
        probs[(seed + 2) % len(labels)] = 0.024
        probs[(seed + 3) % len(labels)] = 0.012

    probs /= probs.sum()
    return probs


def predict_waste(image: Image.Image, demo_hint: str | None = None) -> dict[str, Any]:
    """Melakukan prediksi kategori sampah dari gambar PIL."""
    start_time = time.perf_counter()
    model_path = find_model_path()
    class_names = load_class_names()

    if model_path is not None:
        model = load_ai_model(str(model_path))
        input_tensor = preprocess_image(image)
        predictions = model.predict(input_tensor, verbose=0)[0]
        probs = np.asarray(predictions, dtype=float)
        if probs.sum() <= 0 or probs.max() > 1.0 or probs.min() < 0.0:
            exp_p = np.exp(probs - np.max(probs))
            probs = exp_p / exp_p.sum()
        mode = "model"
    else:
        probs = _generate_demo_probabilities(image, class_names, demo_hint)
        mode = "demo"

    elapsed_ms = max(1, int((time.perf_counter() - start_time) * 1000))
    if mode == "demo":
        elapsed_ms = 42

    predicted_index = int(np.argmax(probs))
    predicted_class = (
        class_names[predicted_index]
        if predicted_index < len(class_names)
        else f"kelas_{predicted_index}"
    )
    confidence = float(probs[predicted_index]) * 100.0

    sorted_indices = np.argsort(probs)[::-1]
    all_scores = []
    for idx in sorted_indices:
        lbl = class_names[int(idx)] if int(idx) < len(class_names) else f"kelas_{idx}"
        info = get_category_info(lbl)
        all_scores.append(
            {
                "label": lbl,
                "short_name": info["display_name"],
                "confidence": round(float(probs[int(idx)]) * 100.0, 2),
                "is_primary": int(idx) == predicted_index,
            }
        )

    top_info = get_category_info(predicted_class)
    return {
        "mode": mode,
        "label": predicted_class,
        "display_name": top_info["display_name"],
        "description": top_info["description"],
        "confidence": round(confidence, 2),
        "latency_ms": elapsed_ms,
        "all_scores": all_scores,
        "tip": top_info["tip"],
        "bin_color": top_info["bin_color"],
    }


# def inject_custom_css() -> None:
#     """Menyuntikkan CSS kustom sesuai desain Stitch EcoVision AI."""
#     st.markdown(
#         """
#         <style>
#         @import url('https://fonts.googleapis.com/css2?family=Alata&family=Instrument+Sans:wght@400;500;600;700&family=Spline+Sans+Mono:wght@500;600&display=swap');

#         :root {
#             --deep-emerald: #10B981;
#             --forest-green: #065F46;
#             --soft-off-white: #F8FAFC;
#             --crisp-white: #FFFFFF;
#             --subtle-border: #E2E8F0;
#             --dark-slate: #0F172A;
#             --muted-gray: #64748B;
#             --emerald-tint: #ECFDF5;
#             --emerald-border: #A7F3D0;
#         }

#         html, body, [class*="css"] {
#             font-family: 'Instrument Sans', sans-serif;
#             color: var(--dark-slate);
#         }

#         .stApp {
#             background-color: var(--soft-off-white);
#         }

#         section[data-testid="stSidebar"] {
#             background-color: var(--crisp-white);
#             border-right: 1px solid var(--subtle-border);
#         }

#         h1, h2, h3, .eco-headline {
#             font-family: 'Alata', sans-serif !important;
#             color: var(--dark-slate);
#         }

#         .eco-mono {
#             font-family: 'Spline Sans Mono', monospace;
#         }

#         .eco-brand {
#             display: flex;
#             align-items: center;
#             gap: 12px;
#             margin-bottom: 12px;
#         }
#         .eco-brand-icon {
#             width: 40px;
#             height: 40px;
#             border-radius: 12px;
#             background-color: var(--forest-green);
#             color: #FFFFFF;
#             display: flex;
#             align-items: center;
#             justify-content: center;
#             font-size: 20px;
#             flex-shrink: 0;
#             box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
#         }
#         .eco-brand-title {
#             font-family: 'Alata', sans-serif;
#             font-size: 20px;
#             line-height: 1.2;
#             color: var(--dark-slate);
#         }
#         .eco-brand-sub {
#             font-size: 13px;
#             color: var(--muted-gray);
#         }

#         .eco-status-card {
#             background-color: var(--soft-off-white);
#             border: 1px solid var(--subtle-border);
#             border-radius: 12px;
#             padding: 16px;
#             margin-top: 12px;
#         }
#         .eco-status-header {
#             display: flex;
#             align-items: center;
#             justify-content: space-between;
#             padding-bottom: 8px;
#             border-bottom: 1px solid var(--subtle-border);
#             margin-bottom: 8px;
#         }
#         .eco-status-dot {
#             display: inline-block;
#             width: 10px;
#             height: 10px;
#             border-radius: 9999px;
#             margin-right: 6px;
#         }
#         .eco-status-row {
#             display: flex;
#             justify-content: space-between;
#             font-size: 13px;
#             margin-bottom: 4px;
#         }

#         .eco-page-header {
#             border-bottom: 1px solid var(--subtle-border);
#             padding-bottom: 16px;
#             margin-bottom: 24px;
#         }
#         .eco-header-top {
#             display: flex;
#             flex-wrap: wrap;
#             align-items: center;
#             justify-content: space-between;
#             gap: 12px;
#         }
#         .eco-title {
#             font-family: 'Alata', sans-serif;
#             font-size: 32px;
#             line-height: 1.2;
#             margin: 0;
#             color: var(--dark-slate);
#         }
#         .eco-pill-tag {
#             display: inline-flex;
#             align-items: center;
#             gap: 6px;
#             background: var(--crisp-white);
#             border: 1px solid var(--subtle-border);
#             border-radius: 9999px;
#             padding: 6px 12px;
#             font-size: 12px;
#             font-weight: 600;
#             color: #5B697E;
#             box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
#         }
#         .eco-subtitle {
#             font-size: 15px;
#             color: #5B697E;
#             margin-top: 8px;
#             margin-bottom: 0;
#             max-width: 780px;
#         }

#         .eco-card {
#             background-color: var(--crisp-white);
#             border: 1px solid var(--subtle-border);
#             border-radius: 12px;
#             padding: 20px 24px;
#             box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
#             margin-bottom: 16px;
#         }
#         .eco-card-header {
#             display: flex;
#             align-items: flex-start;
#             justify-content: space-between;
#             gap: 12px;
#             margin-bottom: 14px;
#         }
#         .eco-card-title {
#             font-family: 'Alata', sans-serif;
#             font-size: 20px;
#             margin: 0;
#             color: var(--dark-slate);
#         }
#         .eco-card-sub {
#             font-size: 13px;
#             color: #5B697E;
#             margin: 2px 0 0 0;
#         }
#         .eco-mono-badge {
#             font-family: 'Spline Sans Mono', monospace;
#             font-size: 12px;
#             font-weight: 500;
#             color: #5B697E;
#             background: #F1F5F9;
#             padding: 4px 10px;
#             border-radius: 6px;
#             white-space: nowrap;
#         }

#         .eco-result-row {
#             display: flex;
#             flex-wrap: wrap;
#             align-items: center;
#             justify-content: space-between;
#             gap: 10px;
#             padding: 14px 16px;
#             background-color: var(--soft-off-white);
#             border: 1px solid var(--subtle-border);
#             border-radius: 12px;
#             margin: 14px 0;
#         }
#         .eco-badge-cat {
#             display: inline-flex;
#             align-items: center;
#             gap: 6px;
#             background-color: var(--emerald-tint);
#             border: 1px solid var(--emerald-border);
#             color: var(--forest-green);
#             padding: 6px 14px;
#             border-radius: 9999px;
#             font-size: 14px;
#             font-weight: 600;
#         }
#         .eco-badge-conf {
#             display: inline-flex;
#             align-items: center;
#             background-color: rgba(16, 185, 129, 0.12);
#             border: 1px solid var(--emerald-border);
#             color: var(--forest-green);
#             padding: 6px 14px;
#             border-radius: 9999px;
#             font-family: 'Spline Sans Mono', monospace;
#             font-size: 14px;
#             font-weight: 600;
#         }

#         .eco-prob-item {
#             margin-bottom: 10px;
#         }
#         .eco-prob-label-row {
#             display: flex;
#             justify-content: space-between;
#             font-size: 13px;
#             margin-bottom: 4px;
#         }
#         .eco-prob-track {
#             width: 100%;
#             height: 10px;
#             background-color: #F1F5F9;
#             border-radius: 9999px;
#             overflow: hidden;
#         }
#         .eco-prob-fill-primary {
#             height: 100%;
#             background-color: var(--deep-emerald);
#             border-radius: 9999px;
#         }
#         .eco-prob-fill-secondary {
#             height: 100%;
#             background-color: #CBD5E1;
#             border-radius: 9999px;
#         }

#         .eco-rec-box {
#             background-color: var(--emerald-tint);
#             border: 1px solid var(--emerald-border);
#             border-radius: 12px;
#             padding: 16px;
#             display: flex;
#             align-items: flex-start;
#             gap: 12px;
#             margin-top: 14px;
#         }
#         .eco-rec-icon {
#             width: 38px;
#             height: 38px;
#             border-radius: 9999px;
#             background: var(--crisp-white);
#             border: 1px solid var(--emerald-border);
#             display: flex;
#             align-items: center;
#             justify-content: center;
#             font-size: 18px;
#             flex-shrink: 0;
#         }
#         .eco-rec-title {
#             font-size: 15px;
#             font-weight: 600;
#             color: var(--forest-green);
#             margin: 0 0 4px 0;
#         }
#         .eco-rec-text {
#             font-size: 14px;
#             color: var(--forest-green);
#             margin: 0;
#             line-height: 1.5;
#         }

#         div.stButton > button[kind="primary"] {
#             background-color: var(--forest-green);
#             border-color: var(--forest-green);
#             color: #FFFFFF;
#             border-radius: 8px;
#             font-weight: 600;
#             padding: 0.55rem 1.25rem;
#         }
#         div.stButton > button[kind="primary"]:hover {
#             background-color: #1B6B51;
#             border-color: #1B6B51;
#         }

#         .eco-kpi-card {
#             background: var(--crisp-white);
#             border: 1px solid var(--subtle-border);
#             border-radius: 12px;
#             padding: 16px 20px;
#             box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
#         }
#         .eco-kpi-label {
#             font-size: 13px;
#             color: var(--muted-gray);
#             margin-bottom: 4px;
#         }
#         .eco-kpi-value {
#             font-family: 'Alata', sans-serif;
#             font-size: 24px;
#             color: var(--dark-slate);
#         }
#         </style>
#         """,
#         unsafe_allow_html=True,
#     )


def create_sample_image(sample_key: str) -> Image.Image:
    """Memuat gambar sampel dari assets/samples/ atau membuat ilustrasi placeholder."""
    for ext in ("jpg", "jpeg", "png"):
        candidate = ASSETS_SAMPLES_DIR / f"{sample_key}.{ext}"
        if candidate.exists():
            return Image.open(candidate).convert("RGB")

    palette = {
        "plastic": ((224, 242, 254), (16, 185, 129), "Botol Plastik"),
        "cardboard": ((254, 243, 199), (146, 64, 14), "Kardus Bekas"),
        "paper": ((219, 234, 254), (30, 64, 175), "Kertas Bekas"),
        "metal": ((241, 245, 249), (51, 65, 85), "Kaleng Logam"),
    }
    bg_color, fg_color, label = palette.get(
        sample_key, ((241, 245, 249), (15, 23, 42), sample_key.title())
    )
    img = Image.new("RGB", (400, 260), color=bg_color)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([90, 50, 310, 210], radius=24, outline=fg_color, width=5)
    draw.text((135, 120), f"Sampel: {label}", fill=fg_color)
    return img


def init_session_state() -> None:
    """Inisialisasi state aplikasi."""
    if "history" not in st.session_state:
        st.session_state.history = []
    if "active_sample" not in st.session_state:
        st.session_state.active_sample = "plastic"
    if "last_result" not in st.session_state:
        sample_img = create_sample_image("plastic")
        st.session_state.last_image = sample_img
        st.session_state.last_source = "Contoh: Plastik"
        st.session_state.last_result = predict_waste(sample_img, demo_hint="plastic")


def render_sidebar() -> tuple[str, str]:
    """Merender sidebar EcoVision AI dan mengembalikan (halaman_aktif, mode_input)."""
    with st.sidebar:
        st.markdown(
            """
            <div class="eco-brand">
                <div class="eco-brand-icon">♻️</div>
                <div>
                    <div class="eco-brand-title">EcoVision AI</div>
                    <div class="eco-brand-sub">Klasifikasi Sampah</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption("MENU")
        page = st.radio(
            "Menu Aplikasi",
            options=["Klasifikasi Sampah", "Performa Model", "Panduan Pemilahan"],
            label_visibility="collapsed",
        )

        st.divider()
        st.caption("MODE INPUT")
        input_mode = st.radio(
            "Mode Input",
            options=["Upload Gambar", "Kamera Real-Time"],
            label_visibility="collapsed",
            disabled=(page != "Klasifikasi Sampah"),
        )

        model_path = find_model_path()
        num_classes = len(load_class_names())
        if model_path is not None:
            dot_color = "#10B981"
            status_label = "Siap"
            status_color = "#065F46"
        else:
            dot_color = "#F59E0B"
            status_label = "Mode Demo"
            status_color = "#92400E"

        st.markdown(
            f"""
            <div class="eco-status-card">
                <div class="eco-status-header">
                    <span style="font-size: 12px; font-weight: 600;">
                        <span class="eco-status-dot" style="background-color: {dot_color};"></span>
                        Status Model
                    </span>
                    <span class="eco-mono" style="font-size: 12px; color: {status_color}; font-weight: 600;">
                        {status_label}
                    </span>
                </div>
                <div class="eco-status-row">
                    <span style="color: #64748B;">Model:</span>
                    <span class="eco-mono" style="font-weight: 600;">MobileNetV2 (CNN)</span>
                </div>
                <div class="eco-status-row">
                    <span style="color: #64748B;">Kelas:</span>
                    <span class="eco-mono" style="color: #065F46; font-weight: 600;">{num_classes} Kategori</span>
                </div>
                <div class="eco-status-row" style="margin-bottom: 0;">
                    <span style="color: #64748B;">Input:</span>
                    <span class="eco-mono" style="font-weight: 600;">224x224 px</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return page, input_mode


def render_page_header(title: str, subtitle: str, tag: str = "Sistem Klasifikasi Sampah Cerdas") -> None:
    """Merender header utama halaman."""
    st.markdown(
        f"""
        <div class="eco-page-header">
            <div class="eco-header-top">
                <h1 class="eco-title">{title}</h1>
                <span class="eco-pill-tag">🧠 {tag}</span>
            </div>
            <p class="eco-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def record_history(source_name: str, result: dict[str, Any]) -> None:
    """Menyimpan hasil klasifikasi ke riwayat sesi."""
    st.session_state.history.insert(
        0,
        {
            "Waktu": datetime.now().strftime("%H:%M:%S"),
            "Sumber Gambar": source_name,
            "Kategori Terdeteksi": result["display_name"],
            "Skor (%)": f"{result['confidence']:.2f}%",
            "Latensi": f"{result['latency_ms']} ms",
        },
    )
    st.session_state.history = st.session_state.history[:20]


def render_classifier_page(input_mode: str) -> None:
    """Halaman utama: Panel Input Gambar (kiri) & Hasil Prediksi Model (kanan)."""
    render_page_header(
        "Klasifikasi Jenis Sampah Otomatis",
        "Unggah foto sampah atau gunakan kamera untuk mendeteksi jenis sampah dan cara pengelolaannya menggunakan Deep Learning.",
    )

    if find_model_path() is None:
        st.info(
            "Aplikasi berjalan dalam **Mode Demo** karena `model/waste_classifier.keras` belum ditemukan di folder `model/`. "
            "Jika sudah ada, pastikan file model dan `class_names.json` berada di dalam folder `model/`."
        )

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown(
            """
            <div class="eco-card">
                <div class="eco-card-header">
                    <div>
                        <h2 class="eco-card-title">Panel Input Gambar</h2>
                        <p class="eco-card-sub">Pilih atau seret gambar sampah untuk mulai deteksi</p>
                    </div>
                    <span class="eco-mono-badge">JPG / PNG</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_image: Image.Image | None = None
        source_name = ""

        if input_mode == "Upload Gambar":
            uploaded_file = st.file_uploader(
                "Pilih gambar sampah dari perangkat kamu (JPG, JPEG, PNG)",
                type=["jpg", "jpeg", "png"],
            )
            if uploaded_file is not None:
                selected_image = Image.open(uploaded_file).convert("RGB")
                source_name = uploaded_file.name

            if st.button("🔍 Klasifikasikan Sampah", type="primary", use_container_width=True):
                if selected_image is not None:
                    with st.spinner("AI sedang menganalisis gambar..."):
                        result = predict_waste(selected_image)
                    st.session_state.last_image = selected_image
                    st.session_state.last_source = source_name
                    st.session_state.last_result = result
                    record_history(source_name, result)
                else:
                    st.warning("Silakan unggah gambar terlebih dahulu atau klik salah satu contoh gambar di bawah.")
        else:
            camera_photo = st.camera_input(
                "Arahkan objek sampah ke kamera perangkat Anda untuk klasifikasi langsung."
            )
            if camera_photo is not None:
                selected_image = Image.open(camera_photo).convert("RGB")
                source_name = f"Kamera ({datetime.now().strftime('%H:%M:%S')})"
                if st.button("📸 Ambil & Klasifikasikan Foto", type="primary", use_container_width=True):
                    with st.spinner("AI sedang menganalisis gambar..."):
                        result = predict_waste(selected_image)
                    st.session_state.last_image = selected_image
                    st.session_state.last_source = source_name
                    st.session_state.last_result = result
                    record_history(source_name, result)

        st.markdown("---")
        st.markdown("**Coba Contoh Gambar:**")
        sample_defs = [
            ("plastic", "Plastik"),
            ("cardboard", "Kardus"),
            ("paper", "Kertas"),
            ("metal", "Logam"),
        ]
        sample_cols = st.columns(4, gap="small")
        for col, (s_key, s_label) in zip(sample_cols, sample_defs):
            with col:
                s_img = create_sample_image(s_key)
                st.image(s_img, use_container_width=True)
                if st.button(s_label, key=f"sample_{s_key}", use_container_width=True):
                    with st.spinner("AI sedang menganalisis gambar..."):
                        res = predict_waste(s_img, demo_hint=s_key)
                    st.session_state.active_sample = s_key
                    st.session_state.last_image = s_img
                    st.session_state.last_source = f"Contoh: {s_label}"
                    st.session_state.last_result = res
                    record_history(f"Contoh: {s_label}", res)

    with col_right:
        res = st.session_state.last_result
        st.markdown(
            f"""
            <div class="eco-card">
                <div class="eco-card-header" style="margin-bottom: 0;">
                    <div>
                        <h2 class="eco-card-title">Hasil Prediksi AI</h2>
                        <p class="eco-card-sub">Pratinjau gambar ({st.session_state.last_source})</p>
                    </div>
                    <span class="eco-mono-badge">{res['latency_ms']} ms</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.image(st.session_state.last_image, use_container_width=True)

        st.markdown(
            f"""
            <div class="eco-result-row">
                <span class="eco-badge-cat">✓ Kategori: {res['display_name']}</span>
                <span class="eco-badge-conf">{res['confidence']:.2f}% Confidence</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Skor Setiap Kategori**")
        bars_html = ""
        for item in res["all_scores"]:
            fill_cls = "eco-prob-fill-primary" if item["is_primary"] else "eco-prob-fill-secondary"
            txt_color = "#0F172A" if item["is_primary"] else "#64748B"
            val_color = "#065F46" if item["is_primary"] else "#64748B"
            weight = "600" if item["is_primary"] else "400"
            bars_html += f"""
            <div class="eco-prob-item">
                <div class="eco-prob-label-row">
                    <span style="color: {txt_color}; font-weight: {weight};">{item['short_name']}</span>
                    <span class="eco-mono" style="color: {val_color}; font-weight: 600;">{item['confidence']:.2f}%</span>
                </div>
                <div class="eco-prob-track">
                    <div class="{fill_cls}" style="width: {min(100.0, max(0.0, item['confidence']))}%;"></div>
                </div>
            </div>
            """
        st.markdown(bars_html, unsafe_allow_html=True)

        st.markdown(
            f"""
            <div class="eco-rec-box">
                <div class="eco-rec-icon">♻️</div>
                <div>
                    <p class="eco-rec-title">{res['description']} (Tong {res['bin_color']})</p>
                    <p class="eco-rec-text">{res['tip']}</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            "Persentase merupakan skor keluaran model, bukan jaminan bahwa prediksi selalu benar."
        )


def render_model_performance_page() -> None:
    """Halaman kedua: Evaluasi Model & Riwayat Klasifikasi."""
    render_page_header(
        "Evaluasi Model & Statistik Klasifikasi",
        "Ringkasan performa arsitektur MobileNetV2 pada dataset uji serta riwayat klasifikasi sesi berjalan.",
    )

    num_classes = len(load_class_names())
    kpi_cols = st.columns(4, gap="medium")
    kpis = [
        ("Arsitektur Model", "MobileNetV2"),
        ("File Model", "waste_classifier.keras"),
        ("Jumlah Kelas", f"{num_classes} Kategori"),
        ("Input Gambar", "224 x 224 px"),
    ]
    for col, (label, val) in zip(kpi_cols, kpis):
        with col:
            st.markdown(
                f"""
                <div class="eco-kpi-card">
                    <div class="eco-kpi-label">{label}</div>
                    <div class="eco-kpi-value">{val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    m_col1, m_col2 = st.columns(2, gap="large")

    with m_col1:
        st.markdown("**Confusion Matrix**")
        cm_path = ASSETS_METRICS_DIR / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), use_container_width=True)
        else:
            st.info("Simpan gambar `confusion_matrix.png` dari evaluasi model ke `assets/metrics/` untuk menampilkannya di sini.")

    with m_col2:
        st.markdown("**Training & Validation Accuracy Curve**")
        curve_path = ASSETS_METRICS_DIR / "training_curve.png"
        if curve_path.exists():
            st.image(str(curve_path), use_container_width=True)
        else:
            st.info("Simpan gambar `training_curve.png` dari evaluasi model ke `assets/metrics/` untuk menampilkannya di sini.")

    st.markdown("### Riwayat Klasifikasi Terbaru")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
    else:
        st.caption("Belum ada riwayat klasifikasi pada sesi ini.")


def render_guide_page() -> None:
    """Halaman ketiga: Panduan Pemilahan Sampah (6 Kategori)."""
    render_page_header(
        "Panduan Pemilahan Sampah",
        "Referensi 6 kategori sampah pada dataset, warna tempat sampah yang disarankan, dan langkah pengelolaan yang tepat.",
    )

    display_keys = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
    cols = st.columns(2, gap="large")
    for idx, key in enumerate(display_keys):
        info = WASTE_CATEGORIES[key]
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="eco-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                        <span style="background:{info['badge_bg']}; color:{info['badge_text']}; padding:4px 12px; border-radius:9999px; font-weight:600; font-size:13px;">
                            {info['display_name']}
                        </span>
                        <span class="eco-mono-badge">Tong: {info['bin_color']}</span>
                    </div>
                    <p style="font-size:14px; color:#0F172A; font-weight:500; margin:0 0 6px 0;">
                        {info['description']}
                    </p>
                    <p style="font-size:13px; color:#475569; margin:0; line-height:1.5;">
                        {info['tip']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    inject_custom_css()
    init_session_state()
    page, input_mode = render_sidebar()

    if page == "Klasifikasi Sampah":
        render_classifier_page(input_mode)
    elif page == "Performa Model":
        render_model_performance_page()
    else:
        render_guide_page()


if __name__ == "__main__":
    main()
