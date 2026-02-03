from ultralytics import YOLO
import os


def yolo_model_yukle(model_yolu: str):
    if not os.path.exists(model_yolu):
        raise FileNotFoundError(f"Model bulunamadı: {model_yolu}")

    print("YOLO modeli yükleniyor...")
    model = YOLO(model_yolu)
    print("YOLO modeli yüklendi")
    return model
