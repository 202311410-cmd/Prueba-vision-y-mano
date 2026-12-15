"""Descarga los modelos de OpenCV Zoo a la carpeta modelos/ (solo hace falta una vez)."""
import urllib.request

from comun import DETECTOR_ONNX, MODELOS, RECONOCEDOR_ONNX

URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
ARCHIVOS = {
    DETECTOR_ONNX: URL + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    RECONOCEDOR_ONNX: URL + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

MODELOS.mkdir(exist_ok=True)
for destino, url in ARCHIVOS.items():
    if destino.exists() and destino.stat().st_size > 100_000:
        print(f"Ya está: {destino.name}")
        continue
    print(f"Descargando {destino.name}...")
    urllib.request.urlretrieve(url, destino)
    print(f"  {destino.stat().st_size / 1e6:.1f} MB")
print("Modelos listos.")
