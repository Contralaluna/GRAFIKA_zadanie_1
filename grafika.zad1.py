import cv2
import numpy as np
from urllib.request import Request, urlopen
import matplotlib.pyplot as plt


source = "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d2/Eisvogel_kingfisher.jpg/640px-Eisvogel_kingfisher.jpg"


def load_image(src: str) -> np.ndarray:
    """Wczytuje obraz z URL lub z pliku lokalnego."""
    if src.lower().startswith(("http://", "https://")):
        
        req = Request(src, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req) as resp:
            data = resp.read()
        arr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Nie udało się zdekodować obrazu z URL (może to nie jest obraz).")
        return img

    
    img = cv2.imread(src, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Nie udało się wczytać obrazu z pliku.")
    return img



img_bgr = load_image(source)
print("Wczytano obraz:", img_bgr.shape)

resized = cv2.resize(img_bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

rotated = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)


plt.figure()
plt.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
plt.title("Oryginalny obraz")
plt.axis("off")

plt.figure()
plt.imshow(rotated, cmap="gray")
plt.title("Po przetworzeniu (grayscale, 50%, obrót 90°)")
plt.axis("off")



print("\nMacierz obrazu (fragment):")
print(rotated)

plt.show()

cv2.imwrite("output_original.png", img_bgr)
cv2.imwrite("output_processed.png", rotated)
print("\nZapisano pliki: output_original.png oraz output_processed.png")
