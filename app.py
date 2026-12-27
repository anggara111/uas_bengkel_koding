
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Memuat modul preprocessing agar kelas custom dapat dikenali
import preprocessing_utils

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="📊",
    layout="wide"
)

# Memuat model dan informasi fitur
@st.cache_resource
def muat_model():
    model = joblib.load("model_terbaik.joblib")
    info_fitur = joblib.load("info_fitur.joblib")
    return model, info_fitur

model_terbaik, info_fitur = muat_model()

# Judul aplikasi
st.title("Prediksi Keinginan Pindah Kerja")
st.write(
    "Aplikasi ini digunakan untuk memprediksi keinginan peserta "
    "pelatihan untuk pindah kerja berdasarkan data yang dimasukkan."
)

st.divider()

# Informasi model
st.subheader("Informasi Model")
col1, col2 = st.columns(2)

with col1:
    st.metric("Model Terbaik", info_fitur["nama_model"])

with col2:
    st.metric("Skenario", info_fitur["skenario"])

st.divider()

# Form input data
st.subheader("Form Data Peserta")
st.write("Silakan isi data peserta untuk melakukan prediksi.")

input_data = {}

with st.form("form_prediksi"):

    for c in info_fitur["kolom_input"]:

        if c in info_fitur["kolom_numerik"]:
            batas = info_fitur["rentang_numerik"][c]

            input_data[c] = st.number_input(
                c.replace("_", " ").title(),
                min_value=float(batas["min"]),
                max_value=float(batas["max"]),
                value=float(batas["median"])
            )

        elif c in info_fitur["kolom_kategorik"]:
            opsi = info_fitur["opsi_kategorik"][c]

            if opsi:
                input_data[c] = st.selectbox(
                    c.replace("_", " ").title(),
                    options=opsi
                )

    tombol_prediksi = st.form_submit_button(
        "Prediksi Keinginan Pindah Kerja"
    )

# Proses prediksi
if tombol_prediksi:

    data_baru = pd.DataFrame(
        [input_data],
        columns=info_fitur["kolom_input"]
    )

    hasil_prediksi = model_terbaik.predict(data_baru)[0]

    st.divider()
    st.subheader("Hasil Prediksi")

    if hasil_prediksi == 1:
        st.error("Hasil: Peserta diprediksi INGIN PINDAH KERJA.")
    else:
        st.success("Hasil: Peserta diprediksi TIDAK INGIN PINDAH KERJA.")

    # Menampilkan probabilitas prediksi jika tersedia
    if hasattr(model_terbaik, "predict_proba"):
        probabilitas = model_terbaik.predict_proba(data_baru)[0]

        st.write("Probabilitas prediksi:")
        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Tidak Ingin Pindah",
                f"{probabilitas[0] * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Ingin Pindah",
                f"{probabilitas[1] * 100:.2f}%"
            )

    with st.expander("Lihat data yang dimasukkan"):
        st.dataframe(data_baru, use_container_width=True)

# Feature importance
st.divider()
st.subheader("Faktor yang Berpengaruh terhadap Prediksi")

try:
    imp_perm = pd.read_csv("feature_importance.csv")

    st.dataframe(
        imp_perm.round(4),
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    urut = imp_perm.head(10).sort_values("penurunan_F1")

    ax.barh(
        urut["fitur"],
        urut["penurunan_F1"],
        xerr=urut["std"]
    )

    ax.set_xlabel("Penurunan F1-Score")
    ax.set_title("10 Fitur Paling Berpengaruh")

    st.pyplot(fig)
    plt.close(fig)

except FileNotFoundError:
    st.info("File feature_importance.csv belum tersedia.")
