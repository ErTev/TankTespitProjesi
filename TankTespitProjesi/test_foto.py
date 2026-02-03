import streamlit as st
import os
import cv2
import tempfile

from utils.yolo_loader import yolo_model_yukle
from utils.yolo_infer import fotograf_ile_tespit



# SAYFA AYARLARI
st.set_page_config(
    page_title="Tank Tespit Sistemi",
    layout="wide"
)

st.title("🚀 Tank Tespit Projesi")
st.write("YOLOv8 tabanlı tank tespit sistemi")


# YOLO MODELİNİ YÜKLE (BİR KEZ)
@st.cache_resource
def modeli_yukle():
    """
    YOLO modelini sadece bir kez yükler.
    Streamlit her yenilendiğinde tekrar yüklenmesini engeller.
    """
    return yolo_model_yukle("models/best.pt")


model = modeli_yukle()


# TAB (SEKME) YAPISI
tabs = st.tabs([
    "🛡️ Tank Tespiti",
    "📊 Model Analizi"
])

# TAB 1: TANK TESPİTİ (FOTOĞRAF)
with tabs[0]:

    st.subheader("📷 Fotoğraf ile Tank Tespiti")

    # Kullanıcıdan fotoğraf al
    yuklenen_dosya = st.file_uploader(
        "Bir fotoğraf seçin",
        type=["jpg", "jpeg", "png"]
    )

    if yuklenen_dosya is not None:

        # Geçici bir dosya oluştur (dosya adı önemli değil)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as gecici_dosya:
            gecici_dosya.write(yuklenen_dosya.read())
            gecici_resim_yolu = gecici_dosya.name

        st.write("Yüklenen fotoğraf:")
        st.image(gecici_resim_yolu, use_column_width=True)

        # Tespit butonu
        if st.button("Tank Tespiti Yap"):

            with st.spinner("Tank tespiti yapılıyor..."):
                sonuc_yolu = fotograf_ile_tespit(
                    model=model,
                    resim_yolu=gecici_resim_yolu
                )

            st.success("Tespit tamamlandı!")

            st.write("Tespit sonucu:")
            st.image(sonuc_yolu, use_column_width=True)


# TAB 2: MODEL ANALİZİ (ŞİMDİLİK BOŞ)
with tabs[1]:
    st.subheader("📊 Model Analizi")
    st.info("Bu alanda Confusion Matrix ve metrikler gösterilecek.")
