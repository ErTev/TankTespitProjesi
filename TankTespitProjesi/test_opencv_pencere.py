import cv2
import numpy as np

print("▶ OpenCV pencere testine girildi")

img = np.zeros((400, 600, 3), dtype=np.uint8)

cv2.putText(
    img,
    "OPENCV PENCERE TEST",
    (30, 220),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2
)

cv2.imshow("PENCERE TEST", img)
print("🪟 Pencere acildi, kapatmak icin bir tusa bas")

cv2.waitKey(0)
cv2.destroyAllWindows()

print("✅ OpenCV pencere testi bitti")
