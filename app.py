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
from sklearn.model_selection import train_test_split

# ==========================================
# 0. PALET WARNA & TEMA VISUAL (DARK MODE)
# ==========================================
BG_MAIN      = "#0B0F19"
BG_CARD      = "#151B2B"
BG_CARD_ALT  = "#1B2338"
BORDER       = "#2A3350"
TEXT_MAIN    = "#FFFFFF"
TEXT_MUTED   = "#D6DDF5"
ACCENT       = "#7C5CFC"
ACCENT_2     = "#22D3EE"
NB_COLOR     = "#38BDF8"
SVM_COLOR    = "#34D399"
POS_COLOR    = "#34D399"
NEG_COLOR    = "#FB7185"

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
# 2a. CUSTOM CSS — DARK / MODERN / SLICK UI (LENGKAP)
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
section[data-testid="stSidebar"] [data-testid="stAlert"] {{
    animation: bounceIn 0.5s ease both;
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

/* ---------- Gradient divider ---------- */
hr {{
    border: none;
    height: 2px;
    background: linear-gradient(90deg, transparent 0%, {ACCENT} 25%, {ACCENT_2} 50%, {ACCENT} 75%, transparent 100%);
    opacity: 0.55;
    margin: 2rem 0;
}}

/* ---------- Anchor scroll offset ---------- */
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

/* ---------- Charts / images (matplotlib output) — glow saat ditekan ---------- */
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
        f"<div class='section-badge' id='{anchor}'><div class='num'>{number}</div><h2>{icon} {title}</h2></div>",
        unsafe_allow_html=True
    )

def pred_badge(model_name, label):
    """Kartu hasil prediksi berbentuk pill dengan warna sesuai sentimen."""
    is_pos = label == 'positif'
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
        nb = joblib.load('nb_model.pkl')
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
    # ---------------- ERROR HANDLING 1: Gagal Baca File ----------------
    try:
        if file_dataset.name.endswith('.csv'):
            df = pd.read_csv(file_dataset)
        else:
            df = pd.read_excel(file_dataset)
    except Exception as e:
        st.error(f"❌ **Gagal membaca file dataset.** Harap pastikan format file sudah benar (CSV/XLSX). Detail error: `{e}`")
        st.stop()
    # -------------------------------------------------------------------

    st.sidebar.success("✅ Dataset dimuat!")
    kolom_teks = st.sidebar.selectbox("Pilih kolom Teks Ulasan:", df.columns)
    kolom_rating = st.sidebar.selectbox("Pilih kolom Rating Aktual:", df.columns)

    if st.sidebar.button("🚀 Hitung & Analisis Sekarang", use_container_width=True):

        # ---------------- ERROR HANDLING 2: Kolom Sama ----------------
        if kolom_teks == kolom_rating:
            st.error("⚠️ **Kesalahan Input:** Kolom untuk 'Teks Ulasan' dan 'Rating Aktual' **tidak boleh sama**. Mohon pilih kolom yang berbeda di panel sebelah kiri.")
            st.stop()
        # -------------------------------------------------------------------

        st.sidebar.markdown(
            f"<div class='quicknav' style='margin-top:1rem;padding:0.7rem 0.5rem;background:{BG_CARD};border:1px solid {BORDER};border-radius:12px;'>"
            f"<p style='color:{TEXT_MUTED};font-size:0.75rem;text-transform:uppercase;letter-spacing:0.08em;margin:0 0 4px 6px;'>Navigasi Cepat</p>"
            f"<a href='#demo-teks'>🧠 Demonstrasi Teks</a>"
            f"<a href='#hasil-metrik'>📊 Hasil Perhitungan</a>"
            f"<a href='#visualisasi'>📈 Visualisasi</a>"
            f"<a href='#tabel-hasil'>📋 Tabel &amp; Download</a>"
            f"</div>",
            unsafe_allow_html=True
        )

        with st.spinner("Mempartisi data (80:20), mengekstraksi fitur, dan menghitung metrik..."):
            # ---------------- ERROR HANDLING 3: Proses Utama ----------------
            try:
                # --- A. PERSIAPAN LABEL AKTUAL ---
                def konversi_aktual(val):
                    try:
                        return 'positif' if float(val) >= 4 else 'negatif'
                    except:
                        return str(val).lower()
                df['Label_Aktual'] = df[kolom_rating].apply(konversi_aktual)
                df['Teks_Bersih'] = df[kolom_teks].apply(preprocessing_text)

                # --- B. PEMBAGIAN DATA 80:20 ---
                df_train, df_test = train_test_split(
                    df,
                    test_size=0.20,
                    random_state=42
                )
                st.success(f"✅ Data berhasil dipartisi: **{len(df_train)}** Data Latih (80%) dan **{len(df_test)}** Data Uji (20%). Evaluasi di bawah ini menggunakan Data Uji.")

                # --- C. PREDIKSI PADA 20% DATA UJI ---
                vektor_test = tfidf.transform(df_test['Teks_Bersih'])
                df_test['Prediksi_NB'] = nb_model.predict(vektor_test)
                df_test['Prediksi_SVM'] = svm_model.predict(vektor_test)

                def normalize_label(val):
                    return 'positif' if str(val).lower() in ['1', 'positif'] else 'negatif'

                df_test['Label_NB'] = df_test['Prediksi_NB'].apply(normalize_label)
                df_test['Label_SVM'] = df_test['Prediksi_SVM'].apply(normalize_label)

                # --- D. PERHITUNGAN METRIK PADA DATA UJI (TERMASUK KELAS NEGATIF) ---
                def hitung_metrik(aktual, prediksi):
                    acc = accuracy_score(aktual, prediksi) * 100

                    # Metrik Kelas Positif
                    prec = precision_score(aktual, prediksi, pos_label='positif', zero_division=0) * 100
                    rec = recall_score(aktual, prediksi, pos_label='positif', zero_division=0) * 100
                    f1 = f1_score(aktual, prediksi, pos_label='positif', zero_division=0) * 100

                    # Metrik Kelas Negatif
                    prec_neg = precision_score(aktual, prediksi, pos_label='negatif', zero_division=0) * 100
                    rec_neg = recall_score(aktual, prediksi, pos_label='negatif', zero_division=0) * 100
                    f1_neg = f1_score(aktual, prediksi, pos_label='negatif', zero_division=0) * 100

                    return acc, prec, rec, f1, prec_neg, rec_neg, f1_neg

                acc_nb, prec_nb, rec_nb, f1_nb, prec_nb_neg, rec_nb_neg, f1_nb_neg = hitung_metrik(df_test['Label_Aktual'], df_test['Label_NB'])
                acc_svm, prec_svm, rec_svm, f1_svm, prec_svm_neg, rec_svm_neg, f1_svm_neg = hitung_metrik(df_test['Label_Aktual'], df_test['Label_SVM'])

                cm_nb = confusion_matrix(df_test['Label_Aktual'], df_test['Label_NB'], labels=['negatif', 'positif'])
                tn_nb, fp_nb, fn_nb, tp_nb = cm_nb.ravel()

                cm_svm = confusion_matrix(df_test['Label_Aktual'], df_test['Label_SVM'], labels=['negatif', 'positif'])
                tn_svm, fp_svm, fn_svm, tp_svm = cm_svm.ravel()

                # ==========================================
                # 4. TAMPILAN DEMONSTRASI BARIS PERTAMA
                # ==========================================
                section_header(1, "🧠", "Demonstrasi Pemrosesan Teks (Dari Data Uji)", "demo-teks")

                teks_asli = str(df_test[kolom_teks].iloc[0])
                st.write("**A. Teks Asli (Data Mentah):**")
                st.info(teks_asli)

                st.write("**B. Tahapan Text Preprocessing:**")
                teks_cf = teks_asli.lower()
                st.markdown("**1. Case Folding:**")
                st.code(teks_cf, language='text')

                teks_clean = re.sub(r'[^a-zA-Z\s]', '', teks_cf).strip()
                st.markdown("**2. Cleaning:**")
                st.code(teks_clean, language='text')

                tokens = word_tokenize(teks_clean)
                st.markdown("**3. Tokenization:**")
                st.code(str(tokens), language='text')

                tokens_clean = [word for word in tokens if word not in list_stopwords]
                teks_final = " ".join(tokens_clean)
                st.markdown("**4. Stopword Removal:**")
                st.success(teks_final)

                st.write("**C. Hasil Prediksi Algoritma:**")
                c_pred1, c_pred2 = st.columns(2)
                with c_pred1:
                    pred_badge("Naive Bayes", df_test['Label_NB'].iloc[0])
                with c_pred2:
                    pred_badge("SVM", df_test['Label_SVM'].iloc[0])
                st.markdown("---")

                # ==========================================
                # 5. TAMPILAN METRIK (DIPERBARUI)
                # ==========================================
                section_header(2, "📊", "Hasil Perhitungan Kinerja Algoritma (20% Data Uji)", "hasil-metrik")
                st.write("Bagian ini menjabarkan rincian matematis untuk evaluasi kelas **Positif** maupun **Negatif** berdasarkan Confusion Matrix.")

                tab1, tab2 = st.tabs(["🧮 Perhitungan Naive Bayes", "🧮 Perhitungan SVM"])

                def render_rumus(tp, tn, fp, fn, acc, prec, rec, f1, prec_neg, rec_neg, f1_neg):
                    total = tp + tn + fp + fn

                    st.markdown(f"**Akurasi Global (Keseluruhan Data):**")
                    st.latex(r"Accuracy = \frac{TP + TN}{Total Data} = \frac{" + str(tp) + " + " + str(tn) + "}{" + str(total) + "} = " + f"{acc/100:.4f}" + r" \rightarrow " + f"{acc:.2f}" + r"\%")

                    st.markdown("---")

                    # --- KELAS POSITIF ---
                    st.markdown(f"<h5 style='color:{POS_COLOR};'>✨ Evaluasi Kelas Positif</h5>", unsafe_allow_html=True)
                    st.info(f"**Elemen:** True Positive (TP) = **{tp}** | True Negative (TN) = **{tn}** | False Positive (FP) = **{fp}** | False Negative (FN) = **{fn}**")

                    c_kiri, c_kanan = st.columns(2)
                    with c_kiri:
                        st.write("**1. Presisi (Precision)**")
                        st.latex(r"Precision = \frac{TP}{TP + FP}")
                        if (tp+fp) > 0:
                            st.latex(r"Precision = \frac{" + str(tp) + "}{" + str(tp+fp) + "} = " + f"{prec/100:.4f}" + r" \rightarrow " + f"{prec:.2f}" + r"\%")
                        else:
                            st.latex(r"Precision = 0")

                        st.write("**2. Sensitivitas (Recall)**")
                        st.latex(r"Recall = \frac{TP}{TP + FN}")
                        if (tp+fn) > 0:
                            st.latex(r"Recall = \frac{" + str(tp) + "}{" + str(tp+fn) + "} = " + f"{rec/100:.4f}" + r" \rightarrow " + f"{rec:.2f}" + r"\%")
                        else:
                            st.latex(r"Recall = 0")

                    with c_kanan:
                        st.write("**3. F1-Score**")
                        st.latex(r"F1\text{-}Score = 2 \times \frac{Precision \times Recall}{Precision + Recall}")
                        if (prec+rec) > 0:
                            p_val = prec / 100.0
                            r_val = rec / 100.0
                            st.latex(r"F1 = 2 \times \frac{" + f"{p_val:.4f} \times {r_val:.4f}" + "}{" + f"{p_val:.4f} + {r_val:.4f}" + "} = " + f"{f1/100:.4f}" + r" \rightarrow " + f"{f1:.2f}" + r"\%")
                        else:
                            st.latex(r"F1\text{-}Score = 0")

                    st.markdown("---")

                    # --- KELAS NEGATIF ---
                    tp_neg, tn_neg, fp_neg, fn_neg = tn, tp, fn, fp

                    st.markdown(f"<h5 style='color:{NEG_COLOR};'>😡 Evaluasi Kelas Negatif</h5>", unsafe_allow_html=True)
                    st.error(f"*(Sudut pandang dibalik)* **Elemen:** True Positive (TP_neg) = **{tp_neg}** | True Negative (TN_neg) = **{tn_neg}** | False Positive (FP_neg) = **{fp_neg}** | False Negative (FN_neg) = **{fn_neg}**")

                    c_kiri_neg, c_kanan_neg = st.columns(2)
                    with c_kiri_neg:
                        st.write("**1. Presisi (Precision) Negatif**")
                        st.latex(r"Precision_{neg} = \frac{TP_{neg}}{TP_{neg} + FP_{neg}}")
                        if (tp_neg+fp_neg) > 0:
                            st.latex(r"Precision_{neg} = \frac{" + str(tp_neg) + "}{" + str(tp_neg+fp_neg) + "} = " + f"{prec_neg/100:.4f}" + r" \rightarrow " + f"{prec_neg:.2f}" + r"\%")
                        else:
                            st.latex(r"Precision_{neg} = 0")

                        st.write("**2. Sensitivitas (Recall) Negatif**")
                        st.latex(r"Recall_{neg} = \frac{TP_{neg}}{TP_{neg} + FN_{neg}}")
                        if (tp_neg+fn_neg) > 0:
                            st.latex(r"Recall_{neg} = \frac{" + str(tp_neg) + "}{" + str(tp_neg+fn_neg) + "} = " + f"{rec_neg/100:.4f}" + r" \rightarrow " + f"{rec_neg:.2f}" + r"\%")
                        else:
                            st.latex(r"Recall_{neg} = 0")

                    with c_kanan_neg:
                        st.write("**3. F1-Score Negatif**")
                        st.latex(r"F1_{neg} = 2 \times \frac{Precision_{neg} \times Recall_{neg}}{Precision_{neg} + Recall_{neg}}")
                        if (prec_neg+rec_neg) > 0:
                            p_val_n = prec_neg / 100.0
                            r_val_n = rec_neg / 100.0
                            st.latex(r"F1_{neg} = 2 \times \frac{" + f"{p_val_n:.4f} \times {r_val_n:.4f}" + "}{" + f"{p_val_n:.4f} + {r_val_n:.4f}" + "} = " + f"{f1_neg/100:.4f}" + r" \rightarrow " + f"{f1_neg:.2f}" + r"\%")
                        else:
                            st.latex(r"F1_{neg} = 0")

                with tab1:
                    render_rumus(tp_nb, tn_nb, fp_nb, fn_nb, acc_nb, prec_nb, rec_nb, f1_nb, prec_nb_neg, rec_nb_neg, f1_nb_neg)
                with tab2:
                    render_rumus(tp_svm, tn_svm, fp_svm, fn_svm, acc_svm, prec_svm, rec_svm, f1_svm, prec_svm_neg, rec_svm_neg, f1_svm_neg)

                st.markdown("---")

                # ==========================================
                # 6. VISUALISASI EVALUASI
                # ==========================================
                section_header(3, "📈", "Visualisasi Evaluasi & Perbandingan Komprehensif (20% Data Uji)", "visualisasi")

                st.info("Keterangan: Seluruh metrik dan grafik di bawah ini dievaluasi secara eksklusif menggunakan **20% Data Uji (Testing Data)**.")

                st.subheader("💡 Ringkasan Performa Utama (Testing Data)")
                col_card1, col_card2, col_card3, col_card4 = st.columns(4)

                selisih_acc = acc_svm - acc_nb
                selisih_f1 = f1_svm - f1_nb
                akurasi_tertinggi = max(acc_svm, acc_nb)

                with col_card1:
                    st.metric(label="Akurasi Tertinggi", value=f"{akurasi_tertinggi:.2f}%", delta="SVM Unggul" if acc_svm >= acc_nb else "NB Unggul")
                with col_card2:
                    st.metric(label="Selisih Akurasi", value=f"{abs(selisih_acc):.2f}%", delta="Keunggulan Model", delta_color="normal")
                with col_card3:
                    st.metric(label="F1-Score Terbaik", value=f"{max(f1_svm, f1_nb):.2f}%", delta=f"Oleh {'SVM' if f1_svm >= f1_nb else 'NB'}")
                with col_card4:
                    st.metric(label="Total Data Uji (20%)", value=f"{len(df_test):,} Baris", delta="Dievaluasi")

                st.markdown("---")

                st.subheader("📊 Perbandingan Multi-Metrik pada Data Uji")
                labels = ['Akurasi', 'Presisi', 'Recall', 'F1-Score']
                nb_metrics = [acc_nb, prec_nb, rec_nb, f1_nb]
                svm_metrics = [acc_svm, prec_svm, rec_svm, f1_svm]

                x = np.arange(len(labels))
                width = 0.35

                fig_multi, ax_multi = plt.subplots(figsize=(10, 4))
                rects1 = ax_multi.bar(x - width/2, nb_metrics, width, label='Naive Bayes', color=NB_COLOR, edgecolor='none')
                rects2 = ax_multi.bar(x + width/2, svm_metrics, width, label='SVM', color=SVM_COLOR, edgecolor='none')

                ax_multi.set_ylabel('Persentase (%)')
                ax_multi.set_title('Komparasi Kinerja Algoritma Berdasarkan 4 Parameter (Data Uji)')
                ax_multi.set_xticks(x)
                ax_multi.set_xticklabels(labels)
                ax_multi.set_ylim(0, 110)
                leg = ax_multi.legend(facecolor=BG_CARD, edgecolor=BORDER)
                for text in leg.get_texts():
                    text.set_color(TEXT_MAIN)

                def autolabel(rects):
                    for rect in rects:
                        height = rect.get_height()
                        ax_multi.annotate(f'{height:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, height), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold', color=TEXT_MAIN)
                autolabel(rects1)
                autolabel(rects2)
                style_dark_fig(fig_multi, ax_multi)
                st.pyplot(fig_multi)
                st.markdown("---")

                st.subheader("🎯 Matriks Kebingungan (Confusion Matrix) - Evaluasi 20% Data")
                col_cm1, col_cm2 = st.columns(2)
                dark_cmap_blue = sns.light_palette(NB_COLOR, as_cmap=True)
                dark_cmap_green = sns.light_palette(SVM_COLOR, as_cmap=True)

                with col_cm1:
                    st.write("**Naive Bayes Confusion Matrix**")
                    fig_nb, ax_nb = plt.subplots(figsize=(5, 4))
                    sns.heatmap(cm_nb, annot=True, fmt='d', cmap=dark_cmap_blue, xticklabels=['Negatif', 'Positif'], yticklabels=['Negatif', 'Positif'], ax=ax_nb, cbar=False, annot_kws={"color": BG_MAIN, "fontweight": "bold"}, linewidths=1, linecolor=BG_CARD)
                    ax_nb.set_xlabel('Prediksi Mesin')
                    ax_nb.set_ylabel('Aktual')
                    style_dark_fig(fig_nb, ax_nb)
                    st.pyplot(fig_nb)

                with col_cm2:
                    st.write("**SVM Confusion Matrix**")
                    fig_svm, ax_svm = plt.subplots(figsize=(5, 4))
                    sns.heatmap(cm_svm, annot=True, fmt='d', cmap=dark_cmap_green, xticklabels=['Negatif', 'Positif'], yticklabels=['Negatif', 'Positif'], ax=ax_svm, cbar=False, annot_kws={"color": BG_MAIN, "fontweight": "bold"}, linewidths=1, linecolor=BG_CARD)
                    ax_svm.set_xlabel('Prediksi Mesin')
                    ax_svm.set_ylabel('Aktual')
                    style_dark_fig(fig_svm, ax_svm)
                    st.pyplot(fig_svm)

                st.markdown("---")

                # --- D. WORD CLOUD ---
                st.subheader("☁️ Analisis Kata Kunci (Word Cloud & Top 10 Kata)")
                from wordcloud import WordCloud
                from collections import Counter

                teks_positif_gabung = " ".join(df_test[df_test['Label_Aktual'] == 'positif']['Teks_Bersih'].astype(str))
                teks_negatif_gabung = " ".join(df_test[df_test['Label_Aktual'] == 'negatif']['Teks_Bersih'].astype(str))

                def wc_dark(text, base_color_hex):
                    return WordCloud(width=500, height=350, background_color=BG_CARD, color_func=make_wc_color_func(base_color_hex), mode='RGB').generate(text)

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
                        style_dark_fig(fig_bp, ax_bp)
                        st.pyplot(fig_bp)
                    else:
                        st.warning("Tidak cukup data.")

                st.markdown("---")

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
                        style_dark_fig(fig_bn, ax_bn)
                        st.pyplot(fig_bn)
                    else:
                        st.warning("Tidak cukup data.")

                # ==========================================
                # 7. TABEL DATA & DOWNLOAD HASIL
                # ==========================================
                st.markdown("---")
                section_header(4, "📋", "Tabel Hasil Prediksi (20% Data Uji)", "tabel-hasil")

                kolom_tampil = [kolom_teks, 'Teks_Bersih', 'Label_Aktual', 'Label_NB', 'Label_SVM']
                st.dataframe(df_test[kolom_tampil], use_container_width=True)

                csv = df_test[kolom_tampil].to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Data Hasil Prediksi (CSV)",
                    data=csv,
                    file_name='hasil_perbandingan_sentimen_data_uji.csv',
                    mime='text/csv',
                )

            except Exception as e:
                # ---------------- ERROR HANDLING CATCH ----------------
                st.error("🚨 **Terjadi kesalahan saat memproses data!**")
                st.warning(
                    f"**Saran perbaikan:**\n"
                    f"1. Pastikan kolom yang dipilih sesuai (satu berisi teks ulasan, satu berisi angka rating/label).\n"
                    f"2. Pastikan dataset tidak terlalu kecil sehingga bisa dipartisi 80:20.\n"
                    f"3. Periksa apakah ada baris data yang kosong/corrupt di dalam file Anda.\n\n"
                    f"**Pesan Error Sistem:** `{e}`"
                )
                st.stop()
                # ------------------------------------------------------

else:
    st.markdown(
        f"<div style='text-align:center;padding:4.5rem 2rem;background:{BG_CARD};border:1px dashed {BORDER};border-radius:20px;margin-top:2rem;animation:floatIn 0.6s ease both;'><div style='font-size:3.4rem;'>📂</div><h3 style='border:none;padding:0;margin-top:0.8rem;color:{TEXT_MAIN};'>Belum Ada Dataset</h3><p style='color:{TEXT_MUTED};max-width:440px;margin:0.5rem auto 0;line-height:1.6;'>Unggah file CSV atau Excel berisi ulasan pengguna di panel sebelah kiri, lalu klik <b style='color:{ACCENT_2};'>🚀 Hitung &amp; Analisis Sekarang</b> untuk mulai membandingkan performa Naive Bayes dan SVM secara otomatis.</p></div>",
        unsafe_allow_html=True
    )