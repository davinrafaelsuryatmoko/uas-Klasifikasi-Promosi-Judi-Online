import re
import unicodedata
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Deteksi Promosi Judi Online",
    page_icon="🛡️",
    layout="centered",
)

# Path relatif terhadap root repositori (menggunakan forward slash otomatis via Path)
BASE_DIR = Path(__file__).resolve().parent.parent
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.joblib"
MODEL_PATH = BASE_DIR / "models" / "model_rf_tuned.joblib"


@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)
    return vectorizer, model


def bersihkan_teks(teks: str) -> str:
    # 1. Normalisasi Unicode (NFKC)
    teks = unicodedata.normalize("NFKC", str(teks))
    # 2. Lowercase
    teks = teks.lower()
    # 3. Hapus URL dan @mention
    teks = re.sub(r"http\S+|www\.\S+", " ", teks)
    teks = re.sub(r"@\w+", " ", teks)
    # 4. Normalisasi leetspeak pada kata campuran huruf-angka (misal g4cor -> gacor)
    tabel_leet = str.maketrans({"4": "a", "3": "e", "1": "i", "0": "o", "5": "s", "7": "t"})
    kata_list = []
    for kata in teks.split():
        if any(c.isalpha() for c in kata) and any(c.isdigit() for c in kata):
            kata = kata.translate(tabel_leet)
        kata_list.append(kata)
    teks = " ".join(kata_list)
    # 5. Sisakan hanya alfabet a-z dan spasi
    teks = re.sub(r"[^a-z\s]", " ", teks)
    teks = re.sub(r"\s+", " ", teks).strip()
    return teks


st.title("Klasifikasi Teks Promosi Judi Online")
st.caption(
    "Model Terbaik: **Random Forest (Tuned) + TF-IDF** | "
    "Test F1-Score: `0.9420` • Accuracy: `95.31%` • ROC-AUC: `0.9903`"
)

try:
    vectorizer, model = load_artifacts()
except FileNotFoundError as e:
    st.error(f"File model tidak ditemukan: {e}")
    st.stop()

contoh_teks = {
    "— Pilih contoh teks —": "",
    "Contoh Promosi 1 (Teks eksplisit)": "Daftar sekarang slot gacor maxwin hari ini bonus new member 100%!",
    "Contoh Promosi 2 (Leetspeak & mention)": "@admin cek bio guys g4c0r b4nget depo 10rb auto jp di situs resmi https://contoh.link",
    "Contoh Non-Promosi (Edukasi/Berita)": "Mari bersama-sama stop judi online karena merusak ekonomi keluarga dan kesehatan mental.",
    "Contoh Non-Promosi (Komentar biasa)": "Videonya keren banget bang, penjelasan materinya gampang dipahami!",
}

pilihan_contoh = st.selectbox("Uji cepat dengan contoh teks:", list(contoh_teks.keys()))

input_teks = st.text_area(
    "Masukkan teks postingan atau komentar YouTube:",
    value=contoh_teks[pilihan_contoh],
    height=130,
    placeholder="Ketik atau tempel komentar di sini...",
)

if st.button("Prediksi Teks", type="primary", use_container_width=True):
    if not input_teks.strip():
        st.warning("Masukkan teks terlebih dahulu sebelum melakukan prediksi.")
    else:
        teks_bersih = bersihkan_teks(input_teks)
        if not teks_bersih:
            st.warning("Teks menjadi kosong setelah pembersihan (hanya berisi tautan, angka, atau simbol).")
        else:
            X_input = vectorizer.transform([teks_bersih])
            prediksi = int(model.predict(X_input)[0])
            probabilitas = model.predict_proba(X_input)[0]
            prob_non_judi, prob_judi = float(probabilitas[0]), float(probabilitas[1])

            st.divider()
            if prediksi == 1:
                st.error(f"**Terdeteksi: PROMOSI JUDI ONLINE** (Keyakinan: **{prob_judi:.2%}**)")
            else:
                st.success(f"**Terdeteksi: BUKAN PROMOSI** (Keyakinan: **{prob_non_judi:.2%}**)")

            col1, col2 = st.columns(2)
            col1.metric("Probabilitas Bukan Promosi (0)", f"{prob_non_judi:.2%}")
            col2.metric("Probabilitas Promosi Judi (1)", f"{prob_judi:.2%}")

            with st.expander("Lihat teks hasil preprocessing"):
                st.code(teks_bersih, language="text")