import streamlit as st
import pandas as pd
import joblib
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ==========================================
# 0. PALET WARNA & TEMA VISUAL (DARK MODE)
# ==========================================
BG_MAIN      = "#0B0F19"   # background utama
BG_CARD      = "#151B2B"   # background kartu/panel
BG_CARD_ALT  = "#1B2338"
BORDER       = "#2A3350"
TEXT_MAIN    = "#FFFFFF"   # putih murni untuk teks utama
TEXT_MUTED   = "#D6DDF5"   # abu-biru sangat terang untuk teks sekunder
ACCENT       = "#7C5CFC"   # ungu - warna utama brand
ACCENT_2     = "#22D3EE"   # cyan - aksen kedua
NB_COLOR     = "#38BDF8"   # biru - Naive Bayes
SVM_COLOR    = "#34D399"   # hijau emerald - SVM
POS_COLOR    = "#34D399"
NEG_COLOR    = "#FB7185"

# Font chart disamakan dengan font UI (Inter) agar terasa satu kesatuan visual
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Inter', 'Arial', 'Helvetica', 'DejaVu Sans']
mpl.rcParams['axes.titleweight'] = 'bold'
mpl.rcParams['axes.titlesize'] = 12
mpl.rcParams['axes.labelsize'] = 10
mpl.rcParams['font.size'] = 10

# ==========================================
# 1. SETUP NLTK & STOPWORDS
# ==========================================
@st.cache_resource
def download_nltk_data():
    for res in ['tokenizers/punkt', 'tokenizers/punkt_tab', 'corpora/stopwords']:
        try:
            nltk.data.find(res)
        except LookupError:
            nltk.download(res.split('/')[-1])
download_nltk_data()

stop_indo = stopwords.words('indonesian')
stop_eng = stopwords.words('english')
stop_custom = ['app', 'apps', 'application', 'game', 'games', 'play', 'store', 'update', 'version']
list_stopwords = set(stop_indo + stop_eng + stop_custom)

def preprocessing_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.strip()
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in list_stopwords]
    return " ".join(tokens)

# ==========================================
# 2. SETUP ANTARMUKA (UI) & MUAT MODEL
# ==========================================
st.set_page_config(page_title="Dashboard Sentimen Dinamis", layout="wide", page_icon="📈")

# ------------------------------------------
# 2a. CUSTOM CSS — DARK / MODERN / SLICK UI
# ------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
}}

/* ---------- Keyframe animations ---------- */
@keyframes fadeInUp {{
    from {{ opacity: 0; transform: translateY(14px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes gradientShift {{
    0%   {{ background-position: 0% 50%; }}
    50%  {{ background-position: 100% 50%; }}
    100% {{ background-position: 0% 50%; }}
}}
@keyframes titleGlow {{
    0%, 100% {{ filter: drop-shadow(0 0 6px rgba(124, 92, 252, 0.25)); }}
    50%      {{ filter: drop-shadow(0 0 16px rgba(34, 211, 238, 0.35)); }}
}}
@keyframes floatIn {{
    from {{ opacity: 0; transform: scale(0.96); }}
    to   {{ opacity: 1; transform: scale(1); }}
}}
@keyframes pulseBorder {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(124, 92, 252, 0.0); }}
    50%      {{ box-shadow: 0 0 0 4px rgba(124, 92, 252, 0.12); }}
}}
@keyframes spinnerGlow {{
    0%, 100% {{ opacity: 0.6; }}
    50%      {{ opacity: 1; }}
}}
@keyframes shimmer {{
    0%   {{ background-position: -400px 0; }}
    100% {{ background-position: 400px 0; }}
}}
@keyframes bounceIn {{
    0%   {{ opacity: 0; transform: scale(0.9) translateY(8px); }}
    60%  {{ opacity: 1; transform: scale(1.02) translateY(-2px); }}
    100% {{ opacity: 1; transform: scale(1) translateY(0); }}
}}

html {{
    scroll-behavior: smooth;
}}

/* ---------- App background (slow moving gradient) ---------- */
.stApp {{
    background: linear-gradient(120deg, #0d1224 0%, #141a30 30%, #0b0f19 60%, #12182b 100%);
    background-size: 300% 300%;
    animation: gradientShift 22s ease infinite;
    color: {TEXT_MAIN};
}}

/* ---------- Fade-in for main content blocks ---------- */
.main .block-container > div {{
    animation: fadeInUp 0.55s ease both;
}}
section[data-testid="stSidebar"] .block-container > div {{
    animation: fadeInUp 0.5s ease both;
}}

/* ---------- Hide default streamlit chrome ---------- */
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
header {{background: transparent !important;}}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {BG_CARD} 0%, {BG_MAIN} 100%);
    border-right: 1px solid {BORDER};
}}
section[data-testid="stSidebar"] h1, 
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {{
    color: {TEXT_MAIN};
}}

/* ---------- Titles ---------- */
h1 {{
    background: linear-gradient(90deg, {ACCENT} 0%, {ACCENT_2} 50%, {ACCENT} 100%);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800 !important;
    letter-spacing: -0.5px;
    padding-bottom: 4px;
    animation: gradientShift 6s ease infinite, titleGlow 3s ease-in-out infinite;
    display: inline-block;
}}
h2, h3 {{
    color: {TEXT_MAIN} !important;
    font-weight: 700 !important;
    border-left: 4px solid {ACCENT};
    padding-left: 12px;
    margin-top: 1.4rem !important;
    animation: fadeInUp 0.5s ease both;
    transition: border-color 0.3s ease, padding-left 0.3s ease;
}}
h2:hover, h3:hover {{
    border-left-color: {ACCENT_2};
    padding-left: 16px;
}}
h4, h5, strong {{
    color: {TEXT_MAIN};
}}
p, li, label, span {{
    color: {TEXT_MUTED};
}}

/* ---------- Cards for markdown separators (garis gradasi, bukan solid polos) ---------- */
hr {{
    border: none;
    height: 2px;
    background: linear-gradient(90deg, transparent 0%, {ACCENT} 25%, {ACCENT_2} 50%, {ACCENT} 75%, transparent 100%);
    opacity: 0.55;
    margin: 2rem 0;
}}

/* ---------- Anchor scroll offset (untuk navigasi cepat sidebar) ---------- */
[id] {{
    scroll-margin-top: 20px;
}}

/* ---------- Sidebar quick-nav links ---------- */
.quicknav a {{
    display: block;
    color: {TEXT_MUTED} !important;
    text-decoration: none;
    padding: 7px 10px;
    border-radius: 8px;
    font-size: 0.88rem;
    font-weight: 500;
    transition: background 0.2s ease, color 0.2s ease, padding-left 0.2s ease;
    margin-bottom: 2px;
}}
.quicknav a:hover {{
    background: rgba(124, 92, 252, 0.15);
    color: {TEXT_MAIN} !important;
    padding-left: 14px;
}}

/* ---------- Section number badge ---------- */
.section-badge {{
    display: flex;
    align-items: center;
    gap: 14px;
    margin-top: 2.2rem;
    margin-bottom: 0.6rem;
    animation: fadeInUp 0.5s ease both;
}}
.section-badge .num {{
    min-width: 40px;
    height: 40px;
    border-radius: 50%;
    background: linear-gradient(135deg, {ACCENT} 0%, {ACCENT_2} 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 1.05rem;
    color: #0B0F19;
    box-shadow: 0 4px 14px rgba(124, 92, 252, 0.45);
    flex-shrink: 0;
}}
.section-badge h2 {{
    margin: 0 !important;
    border: none !important;
    padding: 0 !important;
}}

/* ---------- Prediction pill badge ---------- */
.pred-card {{
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 1rem 1.2rem;
    text-align: center;
    animation: bounceIn 0.55s ease both;
    transition: transform 0.2s ease;
}}
.pred-card:hover {{
    transform: translateY(-3px);
}}
.pred-pill {{
    display: inline-block;
    margin-top: 8px;
    padding: 6px 20px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 1.05rem;
}}

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {{
    background: linear-gradient(135deg, {ACCENT} 0%, #5B3FD6 100%);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.2rem;
    font-weight: 600;
    box-shadow: 0 4px 14px rgba(124, 92, 252, 0.35);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    animation: pulseBorder 2.6s ease infinite;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    transform: translateY(-2px) scale(1.02);
    box-shadow: 0 8px 24px rgba(124, 92, 252, 0.55);
    color: white;
    border: none;
}}
.stButton > button:active, .stDownloadButton > button:active {{
    transform: translateY(0) scale(0.98);
}}

/* ---------- File uploader ---------- */
[data-testid="stFileUploader"] {{
    background: {BG_CARD};
    border: 1px dashed {BORDER};
    border-radius: 12px;
    padding: 0.8rem;
}}

/* ---------- Selectbox ---------- */
[data-testid="stSelectbox"] > div > div {{
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 8px;
    color: {TEXT_MAIN};
}}

/* ---------- Metric cards ---------- */
[data-testid="stMetric"] {{
    background: linear-gradient(160deg, {BG_CARD} 0%, {BG_CARD_ALT} 100%);
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 1rem 1.2rem;
    box-shadow: 0 4px 18px rgba(0,0,0,0.25);
    animation: bounceIn 0.6s ease both;
    transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
}}
[data-testid="stMetric"]:hover {{
    transform: translateY(-4px);
    border-color: {ACCENT};
    box-shadow: 0 10px 28px rgba(124, 92, 252, 0.35);
}}
[data-testid="column"]:nth-of-type(1) [data-testid="stMetric"] {{ animation-delay: 0.05s; }}
[data-testid="column"]:nth-of-type(2) [data-testid="stMetric"] {{ animation-delay: 0.15s; }}
[data-testid="column"]:nth-of-type(3) [data-testid="stMetric"] {{ animation-delay: 0.25s; }}
[data-testid="column"]:nth-of-type(4) [data-testid="stMetric"] {{ animation-delay: 0.35s; }}
[data-testid="stMetricLabel"] {{
    color: {TEXT_MUTED} !important;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-size: 0.76rem !important;
}}
[data-testid="stMetricValue"] {{
    color: {TEXT_MAIN} !important;
    font-weight: 800 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.9rem !important;
}}
[data-testid="stMetricDelta"] svg {{
    display: none;
}}

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] {{
    gap: 6px;
    background: {BG_CARD};
    padding: 6px;
    border-radius: 12px;
    border: 1px solid {BORDER};
}}
.stTabs [data-baseweb="tab"] {{
    border-radius: 8px;
    color: {TEXT_MUTED};
    font-weight: 600;
    padding: 8px 18px;
}}
.stTabs [aria-selected="true"] {{
    background: linear-gradient(135deg, {ACCENT} 0%, #5B3FD6 100%) !important;
    color: white !important;
}}

/* ---------- Alerts (info / success / warning / error) ---------- */
[data-testid="stAlert"] {{
    border-radius: 12px;
    border: 1px solid {BORDER};
    animation: fadeInUp 0.45s ease both;
    transition: transform 0.2s ease;
}}
[data-testid="stAlert"]:hover {{
    transform: translateX(3px);
}}

/* ---------- Code blocks ---------- */
.stCodeBlock, pre {{
    background: {BG_CARD} !important;
    border: 1px solid {BORDER};
    border-radius: 10px !important;
    animation: fadeInUp 0.4s ease both;
}}
code {{
    font-family: 'JetBrains Mono', monospace;
    color: {ACCENT_2} !important;
}}

/* ---------- Dataframe ---------- */
[data-testid="stDataFrame"] {{
    border: 1px solid {BORDER};
    border-radius: 12px;
    overflow: hidden;
    animation: floatIn 0.5s ease both;
    transition: box-shadow 0.3s ease;
}}
[data-testid="stDataFrame"]:hover {{
    box-shadow: 0 8px 24px rgba(124, 92, 252, 0.2);
}}

/* ---------- Charts / images (matplotlib output) — bagian 3. Visualisasi ---------- */
[data-testid="stImage"] {{
    animation: floatIn 0.55s ease both;
    border-radius: 14px;
    overflow: hidden;
    transition: transform 0.25s ease, box-shadow 0.25s ease, filter 0.25s ease;
    cursor: pointer;
}}
[data-testid="stImage"]:hover {{
    transform: scale(1.015);
    box-shadow: 0 0 22px rgba(139, 107, 255, 0.45), 0 0 44px rgba(45, 226, 230, 0.25);
}}
[data-testid="stImage"]:active {{
    transform: scale(0.99);
    box-shadow: 0 0 30px 6px rgba(139, 107, 255, 0.85), 0 0 60px 14px rgba(45, 226, 230, 0.55);
    filter: brightness(1.08);
}}

/* ---------- Spinner ---------- */
.stSpinner > div {{
    border-top-color: {ACCENT} !important;
    animation: spinnerGlow 1.2s ease-in-out infinite, spin 0.8s linear infinite !important;
}}
.stSpinner p {{
    color: {ACCENT_2} !important;
    font-weight: 600;
    animation: spinnerGlow 1.2s ease-in-out infinite;
}}

/* ---------- LaTeX blocks ---------- */
.katex {{
    color: {TEXT_MAIN} !important;
    animation: fadeInUp 0.4s ease both;
}}

/* ---------- Sidebar success/upload confirmation ---------- */
section[data-testid="stSidebar"] [data-testid="stAlert"] {{
    animation: bounceIn 0.5s ease both;
}}
</style>
""", unsafe_allow_html=True)

st.title("📈 Dashboard Analisis Sentimen — NB vs SVM")
st.markdown(
    f"<p style='font-size:1.05rem; color:{TEXT_MUTED};'>Sistem ini membandingkan kinerja "
    f"<b style='color:{NB_COLOR}'>Naive Bayes</b> dan <b style='color:{SVM_COLOR}'>Support Vector Machine</b> "
    f"secara otomatis berdasarkan dataset yang Anda unggah.</p>",
    unsafe_allow_html=True
)

# ------------------------------------------
# 2b. Helper: styling matplotlib untuk dark mode
# ------------------------------------------
def style_dark_fig(fig, axes=None):
    """Terapkan tema gelap konsisten pada figure/axes matplotlib."""
    fig.patch.set_facecolor(BG_CARD)
    if axes is None:
        axes = fig.get_axes()
    elif not isinstance(axes, (list, np.ndarray)):
        axes = [axes]
    for ax in axes:
        ax.set_facecolor(BG_CARD)
        ax.tick_params(colors=TEXT_MUTED, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(BORDER)
        ax.title.set_color(TEXT_MAIN)
        ax.xaxis.label.set_color(TEXT_MUTED)
        ax.yaxis.label.set_color(TEXT_MUTED)
        ax.grid(color=BORDER, alpha=0.4, linewidth=0.6)
    return fig

def section_header(number, icon, title, anchor):
    """Header section dengan badge angka bulat + id anchor untuk navigasi cepat."""
    st.markdown(
        f"<div class='section-badge' id='{anchor}'>"
        f"<div class='num'>{number}</div>"
        f"<h2>{icon} {title}</h2>"
        f"</div>",
        unsafe_allow_html=True
    )

def pred_badge(model_name, label):
    """Kartu hasil prediksi berbentuk pill dengan warna sesuai sentimen."""
    is_pos = label == 'Positif'
    badge_color = POS_COLOR if is_pos else NEG_COLOR
    icon = "✅" if is_pos else "⚠️"
    st.markdown(
        f"<div class='pred-card'>"
        f"<span style='color:{TEXT_MUTED};font-size:0.8rem;text-transform:uppercase;letter-spacing:0.06em;'>{model_name}</span><br>"
        f"<span class='pred-pill' style='background:{badge_color}22;border:1px solid {badge_color};color:{badge_color};'>{icon} {label}</span>"
        f"</div>",
        unsafe_allow_html=True
    )

def make_wc_color_func(base_hex):
    """Color function untuk WordCloud agar konsisten dengan palet aplikasi, bukan colormap generik."""
    r, g, b = int(base_hex[1:3], 16), int(base_hex[3:5], 16), int(base_hex[5:7], 16)
    def color_func(word=None, font_size=None, position=None, orientation=None, font_path=None, random_state=None):
        factor = random_state.uniform(0.55, 1.2) if random_state is not None else 0.9
        rr, gg, bb = min(255, int(r * factor)), min(255, int(g * factor)), min(255, int(b * factor))
        return f"rgb({rr},{gg},{bb})"
    return color_func

@st.cache_resource
def load_models():
    try:
        svm = joblib.load('svm_model.pkl')
        nb = joblib.load('nb_model.pkl')  # Memuat model Naive Bayes
        tfidf = joblib.load('tfidf.pkl')
        if not hasattr(svm, '_effective_probability'):
            svm._effective_probability = False
        return svm, nb, tfidf, True
    except:
        return None, None, None, False

svm_model, nb_model, tfidf, models_loaded = load_models()

if not models_loaded:
    st.error("⚠️ File 'svm_model.pkl', 'nb_model.pkl', atau 'tfidf.pkl' tidak ditemukan di folder!")
    st.stop()

# ==========================================
# 3. AREA UPLOAD & PEMROSESAN
# ==========================================
st.sidebar.header("📂 Upload Dataset")
file_dataset = st.sidebar.file_uploader("Upload CSV/Excel", type=['csv', 'xlsx'])

if file_dataset:
    if file_dataset.name.endswith('.csv'):
        df = pd.read_csv(file_dataset)
    else:
        df = pd.read_excel(file_dataset)

    st.sidebar.success("✅ Dataset dimuat!")
    kolom_teks = st.sidebar.selectbox("Pilih kolom Teks Ulasan:", df.columns)
    kolom_rating = st.sidebar.selectbox("Pilih kolom Rating Aktual (Wajib untuk perhitungan):", df.columns)

    if st.sidebar.button("🚀 Hitung & Analisis Sekarang", use_container_width=True):

        st.sidebar.markdown(
            f"<div class='quicknav' style='margin-top:1rem;padding:0.7rem 0.5rem;"
            f"background:{BG_CARD};border:1px solid {BORDER};border-radius:12px;'>"
            f"<p style='color:{TEXT_MUTED};font-size:0.75rem;text-transform:uppercase;"
            f"letter-spacing:0.08em;margin:0 0 4px 6px;'>Navigasi Cepat</p>"
            f"<a href='#demo-teks'>🧠 Demonstrasi Teks</a>"
            f"<a href='#hasil-metrik'>📊 Hasil Perhitungan</a>"
            f"<a href='#visualisasi'>📈 Visualisasi</a>"
            f"<a href='#tabel-hasil'>📋 Tabel &amp; Download</a>"
            f"</div>",
            unsafe_allow_html=True
        )

        with st.spinner("Mengekstraksi fitur dan menghitung metrik..."):

            # --- A. PERSIAPAN LABEL AKTUAL ---
            def konversi_aktual(val):
                try:
                    return 'Positif' if float(val) >= 4 else 'Negatif'
                except:
                    return str(val)

            df['Label_Aktual'] = df[kolom_rating].apply(konversi_aktual)

            # --- B. PREPROCESSING & TF-IDF SELURUH DATA ---
            df['Teks_Bersih'] = df[kolom_teks].apply(preprocessing_text)
            vektor_all = tfidf.transform(df['Teks_Bersih'])

            # --- C. PREDIKSI (NB & SVM) ---
            df['Prediksi_NB'] = nb_model.predict(vektor_all)
            df['Prediksi_SVM'] = svm_model.predict(vektor_all)

            def normalize_label(val):
                return 'Positif' if str(val) in ['1', 'positif', 'Positif'] else 'Negatif'

            df['Label_NB'] = df['Prediksi_NB'].apply(normalize_label)
            df['Label_SVM'] = df['Prediksi_SVM'].apply(normalize_label)

            # --- D. PERHITUNGAN METRIK DINAMIS ---
            def hitung_metrik(aktual, prediksi):
                acc = accuracy_score(aktual, prediksi) * 100
                prec = precision_score(aktual, prediksi, pos_label='Positif') * 100
                rec = recall_score(aktual, prediksi, pos_label='Positif') * 100
                f1 = f1_score(aktual, prediksi, pos_label='Positif') * 100
                return acc, prec, rec, f1

            acc_nb, prec_nb, rec_nb, f1_nb = hitung_metrik(df['Label_Aktual'], df['Label_NB'])
            acc_svm, prec_svm, rec_svm, f1_svm = hitung_metrik(df['Label_Aktual'], df['Label_SVM'])

            # ==========================================
            # 4. TAMPILAN DEMONSTRASI BARIS PERTAMA
            # ==========================================
            section_header(1, "🧠", "Demonstrasi Pemrosesan Teks (Langkah demi Langkah)", "demo-teks")

            teks_asli = str(df[kolom_teks].iloc[0])
            st.write("**A. Teks Asli (Data Mentah):**")
            st.info(teks_asli)

            st.write("**B. Tahapan Text Preprocessing:**")

            teks_cf = teks_asli.lower()
            st.markdown("**1. Case Folding** (Menyeragamkan menjadi huruf kecil):")
            st.code(teks_cf, language='text')

            teks_clean = re.sub(r'[^a-zA-Z\s]', '', teks_cf).strip()
            st.markdown("**2. Cleaning** (Menghapus tanda baca, angka, dan simbol):")
            st.code(teks_clean, language='text')

            tokens = word_tokenize(teks_clean)
            st.markdown("**3. Tokenization** (Memecah kalimat menjadi token kata):")
            st.code(str(tokens), language='text')

            tokens_clean = [word for word in tokens if word not in list_stopwords]
            teks_final = " ".join(tokens_clean)
            st.markdown("**4. Stopword Removal** (Membuang kata hubung tak bermakna):")
            st.success(teks_final)

            st.write("**C. Hasil Prediksi Algoritma:**")
            c_pred1, c_pred2 = st.columns(2)
            with c_pred1:
                pred_badge("Naive Bayes", df['Label_NB'].iloc[0])
            with c_pred2:
                pred_badge("SVM", df['Label_SVM'].iloc[0])
            st.markdown("---")

            # ==========================================
            # 5. TAMPILAN METRIK DENGAN RUMUS PERHITUNGAN
            # ==========================================
            section_header(2, "📊", "Hasil Perhitungan Kinerja Algoritma", "hasil-metrik")
            st.write("Bagian ini menjabarkan dari mana persentase evaluasi didapatkan berdasarkan rumus elemen Confusion Matrix (True Positive, True Negative, False Positive, dan False Negative) sesuai metodologi penelitian.")

            cm_nb = confusion_matrix(df['Label_Aktual'], df['Label_NB'], labels=['Negatif', 'Positif'])
            tn_nb, fp_nb, fn_nb, tp_nb = cm_nb.ravel()

            cm_svm = confusion_matrix(df['Label_Aktual'], df['Label_SVM'], labels=['Negatif', 'Positif'])
            tn_svm, fp_svm, fn_svm, tp_svm = cm_svm.ravel()

            tab1, tab2 = st.tabs(["🧮 Perhitungan Naive Bayes", "🧮 Perhitungan SVM"])

            def render_rumus(tp, tn, fp, fn, acc, prec, rec, f1):
                total = tp + tn + fp + fn
                st.info(f"**Diketahui Elemen Matriks:** True Positive (TP) = **{tp}** | True Negative (TN) = **{tn}** | False Positive (FP) = **{fp}** | False Negative (FN) = **{fn}**")

                c_kiri, c_kanan = st.columns(2)
                with c_kiri:
                    st.write("**1. Perhitungan Akurasi (Accuracy)**")
                    st.latex(r"Accuracy = \frac{TP + TN}{TP + TN + FP + FN}")
                    st.latex(r"Accuracy = \frac{" + str(tp) + " + " + str(tn) + "}{" + str(tp) + " + " + str(tn) + " + " + str(fp) + " + " + str(fn) + "}")
                    st.latex(r"Accuracy = \frac{" + str(tp+tn) + "}{" + str(total) + "} = " + f"{acc/100:.4f}" + r" \rightarrow " + f"{acc:.2f}" + r"\%")

                    st.write("**2. Perhitungan Presisi (Precision) Kelas Positif**")
                    st.latex(r"Precision = \frac{TP}{TP + FP}")
                    if (tp+fp) > 0:
                        st.latex(r"Precision = \frac{" + str(tp) + "}{" + str(tp) + " + " + str(fp) + "}")
                        st.latex(r"Precision = \frac{" + str(tp) + "}{" + str(tp+fp) + "} = " + f"{prec/100:.4f}" + r" \rightarrow " + f"{prec:.2f}" + r"\%")
                    else:
                        st.latex(r"Precision = 0")

                with c_kanan:
                    st.write("**3. Perhitungan Sensitivitas (Recall) Kelas Positif**")
                    st.latex(r"Recall = \frac{TP}{TP + FN}")
                    if (tp+fn) > 0:
                        st.latex(r"Recall = \frac{" + str(tp) + "}{" + str(tp) + " + " + str(fn) + "}")
                        st.latex(r"Recall = \frac{" + str(tp) + "}{" + str(tp+fn) + "} = " + f"{rec/100:.4f}" + r" \rightarrow " + f"{rec:.2f}" + r"\%")
                    else:
                        st.latex(r"Recall = 0")

                    st.write("**4. Perhitungan Keseimbangan (F1-Score)**")
                    st.latex(r"F1\text{-}Score = 2 \times \frac{Precision \times Recall}{Precision + Recall}")
                    if (prec+rec) > 0:
                        p_val = prec / 100.0
                        r_val = rec / 100.0
                        st.latex(r"F1\text{-}Score = 2 \times \frac{" + f"{p_val:.4f} \times {r_val:.4f}" + "}{" + f"{p_val:.4f} + {r_val:.4f}" + "}")
                        st.latex(r"F1\text{-}Score = " + f"{f1/100:.4f}" + r" \rightarrow " + f"{f1:.2f}" + r"\%")
                    else:
                        st.latex(r"F1\text{-}Score = 0")

            with tab1:
                render_rumus(tp_nb, tn_nb, fp_nb, fn_nb, acc_nb, prec_nb, rec_nb, f1_nb)

            with tab2:
                render_rumus(tp_svm, tn_svm, fp_svm, fn_svm, acc_svm, prec_svm, rec_svm, f1_svm)

            st.markdown("---")

            # ==========================================
            # 6. VISUALISASI EVALUASI & DASHBOARD EKSEKUTIF
            # ==========================================
            section_header(3, "📈", "Visualisasi Evaluasi & Perbandingan Komprehensif", "visualisasi")

            # --- A. METRIC CARDS (KARTU KLIEN / EKSEKUTIF) ---
            st.subheader("💡 Ringkasan Performa Utama")
            col_card1, col_card2, col_card3, col_card4 = st.columns(4)

            selisih_acc = acc_svm - acc_nb
            selisih_f1 = f1_svm - f1_nb
            akurasi_tertinggi = max(acc_svm, acc_nb)

            with col_card1:
                st.metric(label="Akurasi Tertinggi", value=f"{akurasi_tertinggi:.2f}%", delta="SVM Unggul" if acc_svm >= acc_nb else "NB Unggul")
            with col_card2:
                st.metric(label="Selisih Akurasi", value=f"{abs(selisih_acc):.2f}%", delta="Keunggulan Model", delta_color="normal")
            with col_card3:
                st.metric(label="F1-Score Terbaik (SVM)", value=f"{f1_svm:.2f}%", delta=f"{selisih_f1:+.2f}% vs NB")
            with col_card4:
                st.metric(label="Total Data Uji", value=f"{len(df):,} Baris", delta="Processed")

            st.markdown("---")

            # --- B. MULTI-METRIC BAR CHART ---
            st.subheader("📊 Perbandingan Multi-Metrik (Akurasi, Presisi, Recall, F1-Score)")

            labels = ['Akurasi', 'Presisi', 'Recall', 'F1-Score']
            nb_metrics = [acc_nb, prec_nb, rec_nb, f1_nb]
            svm_metrics = [acc_svm, prec_svm, rec_svm, f1_svm]

            x = np.arange(len(labels))
            width = 0.35

            fig_multi, ax_multi = plt.subplots(figsize=(10, 4))
            rects1 = ax_multi.bar(x - width/2, nb_metrics, width, label='Naive Bayes', color=NB_COLOR, edgecolor='none')
            rects2 = ax_multi.bar(x + width/2, svm_metrics, width, label='SVM', color=SVM_COLOR, edgecolor='none')

            ax_multi.set_ylabel('Persentase (%)')
            ax_multi.set_title('Komparasi Kinerja Algoritma Berdasarkan 4 Parameter')
            ax_multi.set_xticks(x)
            ax_multi.set_xticklabels(labels)
            ax_multi.set_ylim(0, 110)
            leg = ax_multi.legend(facecolor=BG_CARD, edgecolor=BORDER)
            for text in leg.get_texts():
                text.set_color(TEXT_MAIN)

            def autolabel(rects):
                for rect in rects:
                    height = rect.get_height()
                    ax_multi.annotate(f'{height:.1f}%',
                                xy=(rect.get_x() + rect.get_width() / 2, height),
                                xytext=(0, 3),
                                textcoords="offset points",
                                ha='center', va='bottom', fontsize=9, fontweight='bold', color=TEXT_MAIN)
            autolabel(rects1)
            autolabel(rects2)
            style_dark_fig(fig_multi, ax_multi)
            st.pyplot(fig_multi)
            st.markdown("---")

            # --- C. CONFUSION MATRIX (2 KOLOM) ---
            st.subheader("🎯 Matriks Kebingungan (Confusion Matrix)")
            col_cm1, col_cm2 = st.columns(2)

            dark_cmap_blue = sns.light_palette(NB_COLOR, as_cmap=True)
            dark_cmap_green = sns.light_palette(SVM_COLOR, as_cmap=True)

            with col_cm1:
                st.write("**Naive Bayes Confusion Matrix**")
                fig_nb, ax_nb = plt.subplots(figsize=(5, 4))
                sns.heatmap(cm_nb, annot=True, fmt='d', cmap=dark_cmap_blue,
                            xticklabels=['Negatif', 'Positif'], yticklabels=['Negatif', 'Positif'],
                            ax=ax_nb, cbar=False, annot_kws={"color": BG_MAIN, "fontweight": "bold"},
                            linewidths=1, linecolor=BG_CARD)
                ax_nb.set_xlabel('Prediksi Mesin')
                ax_nb.set_ylabel('Aktual')
                style_dark_fig(fig_nb, ax_nb)
                st.pyplot(fig_nb)

            with col_cm2:
                st.write("**SVM Confusion Matrix**")
                fig_svm, ax_svm = plt.subplots(figsize=(5, 4))
                sns.heatmap(cm_svm, annot=True, fmt='d', cmap=dark_cmap_green,
                            xticklabels=['Negatif', 'Positif'], yticklabels=['Negatif', 'Positif'],
                            ax=ax_svm, cbar=False, annot_kws={"color": BG_MAIN, "fontweight": "bold"},
                            linewidths=1, linecolor=BG_CARD)
                ax_svm.set_xlabel('Prediksi Mesin')
                ax_svm.set_ylabel('Aktual')
                style_dark_fig(fig_svm, ax_svm)
                st.pyplot(fig_svm)

            st.markdown("---")

            # --- D. WORD CLOUD & TOP-10 KATA ---
            st.subheader("☁️ Analisis Kata Kunci (Word Cloud & Top 10 Kata)")
            st.write("Visualisasi kata kunci yang paling sering muncul dari ulasan pengguna pada kelas positif dan negatif.")

            from wordcloud import WordCloud
            from collections import Counter

            teks_positif_gabung = " ".join(df[df['Label_Aktual'] == 'Positif']['Teks_Bersih'].astype(str))
            teks_negatif_gabung = " ".join(df[df['Label_Aktual'] == 'Negatif']['Teks_Bersih'].astype(str))

            def wc_dark(text, base_color_hex):
                return WordCloud(width=500, height=350, background_color=BG_CARD,
                                  color_func=make_wc_color_func(base_color_hex), mode='RGB').generate(text)

            # --- KELAS POSITIF ---
            st.markdown(f"<h4 style='color:{POS_COLOR}; border-left:4px solid {POS_COLOR}; padding-left:10px;'>✨ Kategori: Sentimen Positif</h4>", unsafe_allow_html=True)
            col_pos1, col_pos2 = st.columns(2)

            with col_pos1:
                st.write("**Word Cloud - Positif**")
                if len(teks_positif_gabung.strip()) > 0:
                    wc_pos = wc_dark(teks_positif_gabung, POS_COLOR)
                    fig_wcp, ax_wcp = plt.subplots(figsize=(5, 4))
                    ax_wcp.imshow(wc_pos, interpolation='bilinear')
                    ax_wcp.axis('off')
                    fig_wcp.patch.set_facecolor(BG_CARD)
                    st.pyplot(fig_wcp)
                else:
                    st.warning("Tidak cukup data teks positif.")

            with col_pos2:
                st.write("**10 Kata Teratas - Sentimen Positif**")
                if len(teks_positif_gabung.strip()) > 0:
                    words_pos = teks_positif_gabung.split()
                    common_pos = Counter(words_pos).most_common(10)
                    df_pos = pd.DataFrame(common_pos, columns=['Kata', 'Frekuensi'])

                    fig_bp, ax_bp = plt.subplots(figsize=(5, 4))
                    sns.barplot(data=df_pos, x='Frekuensi', y='Kata', color=POS_COLOR, ax=ax_bp)
                    ax_bp.set_title("Frekuensi Kemunculan Kata Positif")
                    style_dark_fig(fig_bp, ax_bp)
                    st.pyplot(fig_bp)
                else:
                    st.warning("Tidak cukup data.")

            st.markdown("---")

            # --- KELAS NEGATIF ---
            st.markdown(f"<h4 style='color:{NEG_COLOR}; border-left:4px solid {NEG_COLOR}; padding-left:10px;'>😡 Kategori: Sentimen Negatif</h4>", unsafe_allow_html=True)
            col_neg1, col_neg2 = st.columns(2)

            with col_neg1:
                st.write("**Word Cloud - Negatif**")
                if len(teks_negatif_gabung.strip()) > 0:
                    wc_neg = wc_dark(teks_negatif_gabung, NEG_COLOR)
                    fig_wcn, ax_wcn = plt.subplots(figsize=(5, 4))
                    ax_wcn.imshow(wc_neg, interpolation='bilinear')
                    ax_wcn.axis('off')
                    fig_wcn.patch.set_facecolor(BG_CARD)
                    st.pyplot(fig_wcn)
                else:
                    st.warning("Tidak cukup data teks negatif.")

            with col_neg2:
                st.write("**10 Kata Teratas - Sentimen Negatif**")
                if len(teks_negatif_gabung.strip()) > 0:
                    words_neg = teks_negatif_gabung.split()
                    common_neg = Counter(words_neg).most_common(10)
                    df_neg = pd.DataFrame(common_neg, columns=['Kata', 'Frekuensi'])

                    fig_bn, ax_bn = plt.subplots(figsize=(5, 4))
                    sns.barplot(data=df_neg, x='Frekuensi', y='Kata', color=NEG_COLOR, ax=ax_bn)
                    ax_bn.set_title("Frekuensi Kemunculan Kata Negatif")
                    style_dark_fig(fig_bn, ax_bn)
                    st.pyplot(fig_bn)
                else:
                    st.warning("Tidak cukup data.")

            # ==========================================
            # 7. TABEL DATA & DOWNLOAD HASIL
            # ==========================================
            st.markdown("---")
            section_header(4, "📋", "Tabel Hasil Prediksi Keseluruhan", "tabel-hasil")
            st.write("Tabel di bawah ini menampilkan perbandingan hasil tebakan Naive Bayes dan SVM untuk seluruh dataset.")

            kolom_tampil = [kolom_teks, 'Teks_Bersih', 'Label_Aktual', 'Label_NB', 'Label_SVM']

            st.dataframe(df[kolom_tampil], use_container_width=True)

            csv = df[kolom_tampil].to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Data Hasil Prediksi (CSV)",
                data=csv,
                file_name='hasil_perbandingan_sentimen.csv',
                mime='text/csv',
            )

else:
    st.markdown(
        f"<div style='text-align:center;padding:4.5rem 2rem;background:{BG_CARD};"
        f"border:1px dashed {BORDER};border-radius:20px;margin-top:2rem;animation:floatIn 0.6s ease both;'>"
        f"<div style='font-size:3.4rem;'>📂</div>"
        f"<h3 style='border:none;padding:0;margin-top:0.8rem;color:{TEXT_MAIN};'>Belum Ada Dataset</h3>"
        f"<p style='color:{TEXT_MUTED};max-width:440px;margin:0.5rem auto 0;line-height:1.6;'>"
        f"Unggah file CSV atau Excel berisi ulasan pengguna di panel sebelah kiri, lalu klik "
        f"<b style='color:{ACCENT_2};'>🚀 Hitung &amp; Analisis Sekarang</b> untuk mulai membandingkan "
        f"performa Naive Bayes dan SVM secara otomatis.</p>"
        f"</div>",
        unsafe_allow_html=True
    )
