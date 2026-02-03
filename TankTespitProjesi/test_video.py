from utils.yolo_loader import yolo_model_yukle
from utils.yolo_video import video_ile_tespit
import os

model = yolo_model_yukle("models/best.pt")

video_klasoru = "inputs/videos"

videolar = [
    f for f in os.listdir(video_klasoru)
    if f.lower().endswith((".mp4", ".avi", ".mov"))
]

if not videolar:
    print("inputs/videos içinde video yok")
    exit()

video_yolu = os.path.join(video_klasoru, videolar[0])
print("Kullanılan video:", video_yolu)

video_ile_tespit(model, video_yolu)
