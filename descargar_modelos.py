"""Descarga el modelo de manos de MediaPipe a la carpeta modelos/ (solo hace falta una vez)."""
from pathlib import Path
import urllib.request

MODELOS = Path(__file__).resolve().parent / "modelos"
DESTINO = MODELOS / "hand_landmarker.task"
URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/latest/hand_landmarker.task")

MODELOS.mkdir(exist_ok=True)
if DESTINO.exists() and DESTINO.stat().st_size > 1_000_000:
    print(f"Ya está: {DESTINO.name}")
else:
    print(f"Descargando {DESTINO.name}...")
    urllib.request.urlretrieve(URL, DESTINO)
    print(f"  {DESTINO.stat().st_size / 1e6:.1f} MB")
print("Modelo listo.")
