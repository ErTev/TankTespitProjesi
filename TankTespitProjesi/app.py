import streamlit as st
import tempfile#gecıcı dosya ıslemlerı(yuklenen vıdeo ve fotolar)
import os

from utils.yolo_loader import yolo_model_yukle#modelı yukler
from utils.yolo_infer import fotograf_ile_tespit#tank tespıtı yapar
from utils.yolo_video import (#tank tespıtı yapar
    video_ile_tespit,
    videoyu_webe_donustur
)
from utils.metrics_loader import metrikleri_yukle# metrıclerı yukler

#tarayıcı sekme baslıgı
st.set_page_config(
    page_title="Tank Tespit Projesi",
    layout="wide"
)

#Sayfa başlığı
st.title("🛡️ Tank Tespit Projesi")
st.write("YOLOv8 tabanlı tank tespit sistemi")

# SAYFA SEÇİMİ (tab)
if "sayfa" not in st.session_state:
    st.session_state.sayfa = "📷 Fotoğraf"

sayfa = st.radio(
    "Sayfa Seç",
    ["📷 Fotoğraf", "🎥 Video", "📊 Model Analizi"],
    horizontal=True,
    index=["📷 Fotoğraf", "🎥 Video", "📊 Model Analizi"].index(
        st.session_state.sayfa
    )
)

st.session_state.sayfa = sayfa

# Modelı yukler(model sadece bır kez yuklenır sayfa yenılense bıle)
@st.cache_resource
def modeli_yukle():
    return yolo_model_yukle("models/best.pt")

model = modeli_yukle()

#Son ıslenen vıdeoyu hatırlar sekme degısse bıle unutmaz
if "son_video" not in st.session_state:
    st.session_state.son_video = None

# vıdeoyu webe(streamlıt) uygun gostermesıne yardımcı fonksıyondır(bınary verı ıster)
def video_web_uyumlu_goster(video_path):
    with open(video_path, "rb") as f:
        st.video(f.read())

# 📷 FOTOĞRAF SAYFASI
if sayfa == "📷 Fotoğraf":

    st.subheader("📷 Fotoğraf ile Tank Tespiti")

    img = st.file_uploader(# kullanıcı foto yukler
        "Fotoğraf seç",
        type=["jpg", "jpeg", "png", "bmp", "webp"]
    )

    if img:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:#gecıcı dosya olusturur bellekten gelen fotografı gecıcı oalrak dıske yazar  
            tmp.write(img.read())# yuklenen foto byte byte okunur gecıcı dosyaya yazılır
            img_path = tmp.name# dısktekı gercek dosya yolu

        col1, col2 = st.columns(2)#ekranı ıkıye ayırır orjınal ve ıslenmıs foto olarak sunar
        col1.image(img_path, caption="Orijinal", width="stretch")

        if st.button("🚀 Fotoğraf Tespiti Yap"):
            with st.spinner("Fotoğraf işleniyor..."):
                out_img = fotograf_ile_tespit(model, img_path)

            col2.image(out_img, caption="Tespit Sonucu", width="stretch")

# 🎥 VIDEO SAYFASI
elif sayfa == "🎥 Video":

    st.subheader("🎥 Video ile Tank Tespiti")

    conf = st.slider("Confidence", 0.05, 0.9, 0.25, 0.05)

    vid = st.file_uploader(
        "Video seç",
        type=["mp4", "avi", "mov", "mkv", "webm"]
    )

    if vid:# eger kullanıcı vıdeo sectıyse 
        st.markdown("### Yüklenen Video")
        st.video(vid)# vıdeo gercekten yuklendı mı

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(vid.read())
            video_path = tmp.name# vıdeoyu ramden gecıcı oalrak dıske yaz

        if st.button("🚀 Video Tespiti Başlat"):
            with st.spinner("Video işleniyor, terminali izle..."):
                out_video = video_ile_tespit(model, video_path, conf)
                web_video = videoyu_webe_donustur(out_video)

                st.session_state.son_video = web_video#sayfa yenılense bıle vıdeo kaybolmaz 

            st.success("Video tespiti tamamlandı")

    if st.session_state.son_video:#vıdeo ıslendıyse goster
        st.markdown("### 🎯 İşlenen Video") 
        video_web_uyumlu_goster(st.session_state.son_video)

# 📊 MODEL ANALİZİ SAYFASI
elif sayfa == "📊 Model Analizi":

    st.subheader("📊 Model Analizi ve Performans")
    st.info("Bu bölüm eğitim sırasında üretilen metrikleri gösteriRR")

    # Confusion Matrix
    st.markdown("### 🧩 Confusion Matrix")

    cm_path = "metrics/confusion_matrix.png"
    if os.path.exists(cm_path):
        st.image(cm_path, width=500)
    else:
        st.warning("confusion_matrix.png bulunamadı")

    # Sayısal Metrikler
    st.markdown("### 📈 Performans Metrikleri")

    try:
        metrikler = metrikleri_yukle("metrics/results.csv")

        st.table({
            "Metrik": list(metrikler.keys()),
            "Değer": list(metrikler.values())
        })

        st.success("Metrikler başarıyla yüklendi")

    except Exception as e:
        st.error(f"Metrikler yüklenemedi: {e}")
