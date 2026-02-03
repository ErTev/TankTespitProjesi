import cv2 #vıdeoyu acar frame frame okur yenı vıdeo yazar boundıngboxlu framelerı kaydeder
import os
import uuid #benzersızlık
import subprocess #ffmpeg(web uyumlu video)
import glob #mp4 dosyalarını bulur,listeler


def faststart_video(input_path):
    
    # OpenCV çıktısını web uyumlu mp4 haline getirir
    
    os.makedirs("outputs/videos", exist_ok=True)#çıktı videoları burada tutulur

    output_path = os.path.join(
        "outputs/videos",
        f"tespit_{uuid.uuid4().hex}.mp4" # her vıdeo benzersız ısımlı olur
    )

    cmd = [ # harıcı olarak dısarıdan calısıttırılan kod 
        "ffmpeg", "-y",
        "-i", input_path,
        "-movflags", "faststart",#-movflags baslıgını one alır tarayıcıda hemen oynatır
        "-pix_fmt", "yuv420p",#yuv420 tum tarayıcılar tarafından desteklenen formattır
        output_path
    ]

    subprocess.run(# termınalde gereksız cıktı uretmesın dıye ekledım
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    return output_path


def video_ile_tespit(model, video_path, conf=0.25):#YoloV8,video yolu,güven skoru

    # Video üzerinde YOLO tespiti yapar,
    # çıktıyı outputs/videos içine kaydeder
    print("🎬 Video açıldı:", video_path)

    cap = cv2.VideoCapture(video_path)#videoyu okur acılmazsa hata
    if not cap.isOpened():
        raise RuntimeError("❌ Video açılamadı")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25 #frame frame etıketlenenen vıdeo eskısı ıle aynı oellıkte uretılır
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs("outputs/tmp", exist_ok=True)
    raw_path = os.path.join( #ham vıdeonun dosya yolunu belırler
        "outputs/tmp",
        f"raw_{uuid.uuid4().hex}.mp4"#unıque
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")#vıdeoyu hangı formatta yenıden olusturacak onu belırler
    out = cv2.VideoWriter(raw_path, fourcc, fps, (w, h)) #openCvye bır vdeıo yazacagı bılgısı verılır

    frame_id = 0# framelerı tutmak ıcın degısken
    total_detected = 0 #toplam tespıtlerı tutumak ıcın degısken

    print("🧠 YOLO video tespiti başladı | conf =", conf)

    while True:
        ret, frame = cap.read()
        if not ret: #video biterse 
            break #donguden cıkar

        frame_id += 1 # frame sayısını ılerlettım

        results = model.predict(
            source=frame,# bellektekı anlık goruntu
            conf=conf,#framedekı guven skoru
            imgsz=640,
            device="cpu",#streamlıtın nerede calısacagı
            verbose=False#temınalı gereksız yazılar doldrmasın dıye 
        )

        boxes = results[0].boxes #framedekı boundıngbox sonucu
        detected = len(boxes) if boxes is not None else 0 #framede toplam kac tank bulundu
        total_detected += detected#tum vıdeo boyunca kac tank bulundu

        annotated = results[0].plot() #boundıngbox cızer
        out.write(annotated)#sınıfı yazar 

        if frame_id % 10 == 0:# termınalde yapılan frame frame işelemyı gormek adına
            print(
                f"🧩 Frame {frame_id} | "
                f"Bu frame: {detected} | "
                f"Toplam: {total_detected}"
            )

    cap.release() #video bozuk olursa 
    out.release()#ffmpeg açılmaz 

    print("🔄 Web uyumlu video hazırlanıyor...")
    final_video = faststart_video(raw_path)#web uyumlu vıdeo

    print("✅ Video hazır:", final_video)
    print("🎯 Toplam tespit:", total_detected)

    return final_video#streamlıt ıcın yolu alıp vıdeoyu gosterecek


def son_islenmis_videoyu_bul(video_klasoru="outputs/videos"):
    # outputs/videos içindeki EN SON mp4 videoyu döndürür

    if not os.path.exists(video_klasoru):
        return None #klasor yoksa gosterılecek bırseyde yoktur

    videolar = glob.glob(os.path.join(video_klasoru, "*.mp4"))#tum mp4 vıdeolarını lısteler
    if not videolar:
        return None

    videolar.sort(key=os.path.getctime)#dosyaları olusturulma zamanına gore sıralar
    return videolar[-1]#lısteledıkten sonra lıstenın son elemanını alır


def videoyu_webe_donustur(input_video_path):
    
    # outputs/videos içindeki videoyu
    # web uyumlu hale getirir.
    # ZATEN web ise tekrar dönüştürmez.

    # Zaten webde gozukuyorsa tekrar dönüştürme
    if os.path.basename(input_video_path).startswith("web_"):
        return input_video_path

    web_path = input_video_path.replace(#web için kopya uretılır 
        "tespit_", "web_tespit_", 1
    )

    cmd = [#tarayıcıda uyumlu bır sekılde anında oynasın
        "ffmpeg", "-y",
        "-i", input_video_path,#bu vıdeoyu al
        "-movflags", "faststart",
        "-pix_fmt", "yuv420p",
        web_path
    ]

    subprocess.run(#ffmpegı arka planda calıstırır termınalı kırletmez 
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    return web_path# yenı vıdeoyu dondurur

