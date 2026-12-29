from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Penerimaan Game Steam", page_icon="🎮")


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "model_terbaik.pkl")


b = load_model()
opt = b["options"]

st.title("Apakah game ini akan disukai?")
st.write("Disukai berarti minimal 80% ulasan positif. Data latih berasal dari toko Steam hingga 2019.")
st.caption(f"Model: {b['name']} | AUC uji: {b['test']['AUC']:.3f} | Balanced accuracy: {b['test']['Balanced Acc']:.3f}")

left, right = st.columns(2)
price = left.number_input("Harga (GBP)", 0.0, 210.0, 7.0)
achievements = right.number_input("Jumlah achievement", 0, 10000, 10)
age = left.selectbox("Batas usia", [0, 3, 7, 12, 16, 18])
release = right.date_input("Tanggal rilis", date(2019, 1, 1), date(1997, 1, 1), date(2019, 12, 31))
platforms = st.multiselect("Platform", opt["platforms"], default=["windows"])
genres = st.multiselect("Genre", opt["genres"])
categories = st.multiselect("Kategori", opt["categories"])
english = st.checkbox("Mendukung bahasa Inggris", True)
self_pub = st.checkbox("Diterbitkan oleh developer sendiri", True)

if st.button("Prediksi", type="primary"):
    if not (platforms and genres and categories):
        st.warning("Pilih minimal satu platform, genre, dan kategori.")
    else:
        row = pd.DataFrame([{
            "price": price, "achievements": achievements, "required_age": age,
            "english": int(english), "release_year": release.year,
            "release_month": release.month, "self_published": int(self_pub),
            "platforms": ";".join(platforms), "categories": ";".join(categories),
            "genres": ";".join(genres),
        }])
        score = b["model"].predict_proba(row)[0, 1]
        if b["model"].predict(row)[0] == 1:
            st.success("Cenderung disukai")
        else:
            st.error("Cenderung kurang disukai")
        st.progress(float(score), text=f"Skor model: {score:.2f} (bukan peluang terkalibrasi)")
