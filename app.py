
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import preprocessing_utils

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="Career Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# DESAIN CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #F4F7FB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

[data-testid="stSidebar"] {
    background-color: #10243A;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.hero {
    background: linear-gradient(120deg, #10243A, #176B72);
    padding: 32px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 32px;
    margin-bottom: 8px;
}

.hero p {
    color: #D8E8ED;
    font-size: 15px;
}

.section-title {
    color: #17324D;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 5px;
}

.info-card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    margin-bottom: 15px;
}

.result-card {
    padding: 25px;
    border-radius: 16px;
    margin-top: 15px;
    text-align: center;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #176B72;
    color: white;
    border-radius: 10px;
    border: none;
    min-height: 45px;
    font-weight: 600;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background-color: #12545A;
    color: white;
}

[data-testid="stMetric"] {
    background: white;
    padding: 17px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}

h2, h3 {
    color: #17324D;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# MEMUAT MODEL
# ==========================================

@st.cache_resource
def muat_model():
    model = joblib.load("model_terbaik.joblib")
    info_fitur = joblib.load("info_fitur.joblib")
    return model, info_fitur


model_terbaik, info_fitur = muat_model()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("# 📊 Career Analytics")
    st.caption("Machine Learning Prediction System")

    st.divider()

    st.markdown("### Informasi Model")

    st.write("**Model terbaik:**")
    st.info(info_fitur["nama_model"])

    st.write("**Skenario:**")
    st.info(info_fitur["skenario"])

    st.divider()

    st.markdown("### Tentang Aplikasi")
    st.write(
        "Aplikasi ini menggunakan Machine Learning "
        "untuk memprediksi keinginan peserta pelatihan "
        "dalam berpindah pekerjaan."
    )

    st.divider()

    st.caption("Career Analytics | Data Science Project")


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>Career Prediction Dashboard</h1>
    <p>
        Sistem prediksi keinginan pindah kerja peserta
        berdasarkan karakteristik dan informasi peserta pelatihan.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# INFORMASI MODEL
# ==========================================

st.markdown('<div class="section-title">Ringkasan Model</div>',
            unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Terbaik", info_fitur["nama_model"])

with col2:
    st.metric("Skenario", info_fitur["skenario"])

with col3:
    st.metric("Jumlah Fitur", len(info_fitur["kolom_input"]))

st.divider()


# ==========================================
# FORM INPUT PESERTA
# ==========================================

st.markdown('<div class="section-title">Input Data Peserta</div>',
            unsafe_allow_html=True)

st.write(
    "Lengkapi informasi peserta di bawah ini untuk mendapatkan hasil prediksi."
)

input_data = {}

with st.form("form_prediksi"):

    kolom1, kolom2 = st.columns(2)

    for i, c in enumerate(info_fitur["kolom_input"]):

        kolom_aktif = kolom1 if i % 2 == 0 else kolom2

        with kolom_aktif:

            nama_tampil = c.replace("_", " ").title()

            if c in info_fitur["kolom_numerik"]:

                batas = info_fitur["rentang_numerik"][c]

                nilai_min = float(batas["min"])
                nilai_max = float(batas["max"])
                nilai_tengah = float(batas["median"])

                input_data[c] = st.number_input(
                    nama_tampil,
                    min_value=nilai_min,
                    max_value=nilai_max if nilai_max > nilai_min else None,
                    value=nilai_tengah,
                    disabled=(nilai_min == nilai_max)
                )

            elif c in info_fitur["kolom_kategorik"]:

                opsi = info_fitur["opsi_kategorik"][c]

                if opsi:
                    input_data[c] = st.selectbox(
                        nama_tampil,
                        options=opsi
                    )

    st.write("")

    tombol_prediksi = st.form_submit_button(
        "🔍  ANALISIS & PREDIKSI",
        use_container_width=True
    )


# ==========================================
# PROSES PREDIKSI
# ==========================================

if tombol_prediksi:

    data_baru = pd.DataFrame(
        [input_data],
        columns=info_fitur["kolom_input"]
    )

    try:
        hasil_prediksi = model_terbaik.predict(data_baru)[0]

        probabilitas = None

        if hasattr(model_terbaik, "predict_proba"):
            probabilitas = model_terbaik.predict_proba(data_baru)[0]

        st.divider()

        st.markdown(
            '<div class="section-title">Hasil Analisis Prediksi</div>',
            unsafe_allow_html=True
        )

        if hasil_prediksi == 1:

            st.error(
                "⚠️ PESERTA DIPREDIKSI INGIN PINDAH KERJA"
            )

            st.write(
                "Model mengklasifikasikan peserta ke dalam "
                "kategori ingin pindah kerja."
            )

        else:

            st.success(
                "✅ PESERTA DIPREDIKSI TIDAK INGIN PINDAH KERJA"
            )

            st.write(
                "Model mengklasifikasikan peserta ke dalam "
                "kategori tidak ingin pindah kerja."
            )

        if probabilitas is not None:

            st.markdown("### Probabilitas Prediksi")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Tidak Ingin Pindah",
                    f"{probabilitas[0] * 100:.2f}%"
                )
                st.progress(float(probabilitas[0]))

            with col2:
                st.metric(
                    "Ingin Pindah",
                    f"{probabilitas[1] * 100:.2f}%"
                )
                st.progress(float(probabilitas[1]))

        with st.expander("Lihat detail data peserta"):
            st.dataframe(
                data_baru,
                use_container_width=True
            )

    except Exception as e:
        st.error(f"Terjadi kesalahan saat melakukan prediksi: {e}")


# ==========================================
# FEATURE IMPORTANCE
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">Faktor yang Berpengaruh</div>',
    unsafe_allow_html=True
)

st.write(
    "Berikut merupakan hasil analisis permutation importance "
    "untuk mengetahui kontribusi fitur terhadap performa model."
)

try:

    imp_perm = pd.read_csv("feature_importance.csv")

    col1, col2 = st.columns([1, 1.5])

    with col1:

        st.markdown("#### Peringkat Fitur")
        st.dataframe(
            imp_perm.round(4),
            use_container_width=True,
            hide_index=True
        )

    with col2:

        st.markdown("#### Visualisasi 10 Fitur Teratas")

        urut = (
            imp_perm.head(10)
            .sort_values("penurunan_F1")
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.barh(
            urut["fitur"],
            urut["penurunan_F1"],
            xerr=urut["std"],
            color="#176B72",
            alpha=0.9
        )

        ax.set_xlabel("Penurunan F1-Score")
        ax.set_ylabel("Fitur")
        ax.grid(axis="x", alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

except FileNotFoundError:

    st.info("Data feature importance belum tersedia.")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#718096; padding:15px;">
        <b>Career Analytics</b><br>
        Machine Learning Project | Data Science
    </div>
    """,
    unsafe_allow_html=True
)
