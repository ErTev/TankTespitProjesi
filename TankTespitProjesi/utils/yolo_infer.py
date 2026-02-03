import cv2
import os
import uuid # Daha once aldıgım hatalrdan ders 
            #Aynı isimli dosyalar üst üste yazılmasın
            #Her çıktı tek ve eşsiz olsun


def fotograf_ile_tespit(model, resim_yolu):
    image = cv2.imread(resim_yolu)# opencv ile fotografları okuyoruz
    if image is None:#yol yanlıssa yada foto yoksa haber almak ıcın 
        raise FileNotFoundError("Görüntü okunamadı")

    results = model.predict( # görüntüyü yoloya verir nesne tespiti yapar sonuçalrı dondurur
        source=image,# fotoyu bellekten dogrudan alır
        imgsz=640,
        verbose=False#termınalı geresız mesajlara boguyırdu bogmasın dıye ekledım
    )

    annotated = results[0].plot()# tek fotograf ısledıgı ıcın lıste içinde sonucu doner
                          #plot boudıngboxları cızer sııf adını ve güven deger skorlarını belırtır
    os.makedirs("outputs/images", exist_ok=True) #kalsor olusturur klasor varsa hata donmez
    out_path = os.path.join(
        "outputs/images",
        f"tespit_{uuid.uuid4().hex}.jpg" #(Unıque) aynı gorsel kackere ıslenırse ıslensın aynı dosya adı ıle klasore yazılmaz 
    )

    cv2.imwrite(out_path, annotated) #cızılen goruntuyu dıske yazar
    return out_path #app.py ye doner (arayuzde gostermek ıcın)
