"""Piezas compartidas: modelos, cámara, detección y comparación de rostros.

Modelos (OpenCV Zoo):
  - YuNet: detecta caras y 5 puntos (ojos, nariz, comisuras de la boca).
  - SFace: convierte una cara alineada en un vector de 128 números ("descriptor").
    Dos fotos de la misma persona dan vectores parecidos (similitud coseno alta).
"""
from pathlib import Path
import sys
import unicodedata

import cv2
import numpy as np

# OpenCV 5 avisa de detalles internos de su motor de redes neuronales: solo mostrar errores.
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    pass

CARPETA = Path(__file__).resolve().parent
MODELOS = CARPETA / "modelos"
ROSTROS = CARPETA / "rostros"
DETECTOR_ONNX = MODELOS / "face_detection_yunet_2023mar.onnx"
RECONOCEDOR_ONNX = MODELOS / "face_recognition_sface_2021dec.onnx"

# Similitud coseno a partir de la cual SFace considera que es la misma persona
# (valor recomendado por los autores del modelo). Más alto = más estricto.
UMBRAL = 0.363
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------

def cargar_modelos():
    for modelo in (DETECTOR_ONNX, RECONOCEDOR_ONNX):
        if not modelo.exists():
            sys.exit(f"Falta el modelo {modelo.name}. Ejecuta primero: python descargar_modelos.py")
    detector = cv2.FaceDetectorYN.create(str(DETECTOR_ONNX), "", (320, 320),
                                         score_threshold=0.8, nms_threshold=0.3, top_k=50)
    reconocedor = cv2.FaceRecognizerSF.create(str(RECONOCEDOR_ONNX), "")
    return detector, reconocedor


def detectar(detector, imagen):
    """Devuelve una lista de caras. Cada una: [x, y, ancho, alto, 10 valores de puntos, confianza]."""
    alto, ancho = imagen.shape[:2]
    detector.setInputSize((ancho, alto))
    _, caras = detector.detect(imagen)
    return [] if caras is None else list(caras)


def cara_mayor(caras):
    return max(caras, key=lambda c: c[2] * c[3]) if caras else None


def descriptor(reconocedor, imagen, cara):
    """Alinea la cara (ojos a la misma altura, 112x112) y saca su vector normalizado."""
    alineada = reconocedor.alignCrop(imagen, cara)
    v = reconocedor.feature(alineada).flatten().astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


# ---------------------------------------------------------------------------
# Base de rostros: rostros/<nombre>/*.jpg
# ---------------------------------------------------------------------------

def leer_imagen(ruta):
    """Como cv2.imread, pero funciona con tildes y ñ en la ruta (Windows)."""
    datos = np.fromfile(str(ruta), dtype=np.uint8)
    return cv2.imdecode(datos, cv2.IMREAD_COLOR) if datos.size else None


def guardar_imagen(ruta, imagen):
    ok, datos = cv2.imencode(Path(ruta).suffix or ".jpg", imagen)
    if ok:
        datos.tofile(str(ruta))
    return ok


def cargar_base(detector, reconocedor, carpeta=ROSTROS):
    """Lee cada foto de rostros/<nombre>/ y devuelve (lista de nombres, matriz N x 128)."""
    nombres, vectores = [], []
    carpeta = Path(carpeta)
    personas = sorted(p for p in carpeta.iterdir() if p.is_dir()) if carpeta.exists() else []
    for persona in personas:
        n = 0
        for foto in sorted(persona.iterdir()):
            if foto.suffix.lower() not in EXTENSIONES:
                continue
            imagen = leer_imagen(foto)
            cara = cara_mayor(detectar(detector, imagen)) if imagen is not None else None
            if cara is None:
                print(f"  aviso: no encuentro una cara en {persona.name}/{foto.name}")
                continue
            nombres.append(persona.name)
            vectores.append(descriptor(reconocedor, imagen, cara))
            n += 1
        print(f"  {persona.name}: {n} foto(s)")
    base = np.array(vectores, dtype=np.float32).reshape(-1, 128)
    return nombres, base


def identificar(vector, nombres, base, umbral=UMBRAL):
    """Compara con todas las fotos de la base. Devuelve (nombre o None, similitud)."""
    if len(nombres) == 0:
        return None, 0.0
    similitudes = base @ vector  # coseno: los vectores ya están normalizados
    i = int(np.argmax(similitudes))
    mejor = float(similitudes[i])
    return (nombres[i] if mejor >= umbral else None), mejor


# ---------------------------------------------------------------------------
# Cámara y dibujo
# ---------------------------------------------------------------------------

def abrir_camara(indice):
    # En Windows DirectShow abre la cámara más rápido; si falla, se usa la opción por defecto.
    if sys.platform == "win32":
        cam = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
        if cam.isOpened():
            return cam
    cam = cv2.VideoCapture(indice)
    if not cam.isOpened():
        sys.exit(f"No se pudo abrir la cámara {indice}. Prueba con --camara 1")
    return cam


def sin_tildes(texto):
    """cv2.putText no sabe dibujar tildes ni ñ: se quitan solo para mostrarlas en pantalla."""
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()


def caja_espejo(cara, ancho):
    """Coordenadas de la caja en la imagen volteada (vista tipo espejo)."""
    x, y, w, h = (int(v) for v in cara[:4])
    return ancho - x - w, y, w, h


def etiqueta(imagen, texto, x, y, color):
    texto = sin_tildes(texto)
    (tw, th), base = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y_txt = max(y - 8, th + 6)
    cv2.rectangle(imagen, (x, y_txt - th - 6), (x + tw + 8, y_txt + base - 2), color, -1)
    cv2.putText(imagen, texto, (x + 4, y_txt - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
