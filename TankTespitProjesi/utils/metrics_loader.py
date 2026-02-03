import pandas as pd
import os
import re #metrıclerı yakalasın dıye kullandım


def metrikleri_yukle(csv_yolu="metrics/results.csv"):
    if not os.path.exists(csv_yolu):
        raise FileNotFoundError(f"Metrik dosyası yok: {csv_yolu}")

    df = pd.read_csv(csv_yolu)

    if df.empty:
        raise ValueError("results.csv boş")

    #SON EPOCH (modelın en guncel halı son epochtadır)
    s = df.iloc[-1]

    # AKILLI KOLON BULUCU 
    # (yolo csv dosyalarının sütün adları sürümden sürüme değiyor )
    def bul(regex_list):
        for col in s.index:
            for rgx in regex_list:
                if re.search(rgx, col, re.IGNORECASE):#buyuk kucuk harfe takılma(esnek) ara
                    return float(s[col])
        return None

    precision = bul([r"precision", r"\bP\b"])
    recall = bul([r"recall", r"\bR\b"])
    map50 = bul([r"map.?50"])
    map5095 = bul([r"map.?50.?95", r"\bmap\b"])

    # Metric kontrollerı yapılıyor  dataframe oalrak yazılıyor
    #yoksa bulunamadı cıktısı donuyor
    if precision is None or recall is None:
        raise ValueError(
            f"Precision/Recall bulunamadı. CSV kolonları: {list(df.columns)}"
        )

    if map50 is None: #Map degerlerı bazen yazılmıyordu hataya neden olamasın dıye default 0 atadım
        map50 = 0.0

    if map5095 is None:
        map5095 = 0.0

    # F1 Skoru hesabı
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0
    )

    return {# çıktıları doner
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-Score": round(f1, 4),
        "mAP50": round(map50, 4),
        "mAP50-95": round(map5095, 4),
    }
