"""Controla bloques en pantalla con los gestos de la mano (cámara + MediaPipe).

Uso:
    python manos.py
    python manos.py --camara 1

Gestos (juntando las PUNTAS de los dedos):
    Pulgar + índice                  -> agarrar y mover el bloque que está debajo
    Pulgar + índice + medio          -> borrar el bloque que está debajo
    Los 5 dedos                      -> crear un bloque nuevo
Abre la mano entre un gesto de crear/borrar y el siguiente.

Teclas: C borra todos los bloques, Q o ESC sale.
"""
import argparse
from pathlib import Path
import random
import sys
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (HandLandmarker, HandLandmarkerOptions,
                                           HandLandmarksConnections, RunningMode)
import numpy as np

MODELO = Path(__file__).resolve().parent / "modelos" / "hand_landmarker.task"

# Índices de MediaPipe: 0 = muñeca, 9 = base del dedo medio, y las puntas de cada dedo.
MUNECA, BASE_MEDIO = 0, 9
PULGAR, INDICE, MEDIO, ANULAR, MENIQUE = 4, 8, 12, 16, 20
PUNTAS = (PULGAR, INDICE, MEDIO, ANULAR, MENIQUE)

# Distancias medidas en "tamaños de palma" (muñeca -> base del medio), así funciona
# igual con la mano cerca o lejos de la cámara. Súbelas si te cuesta hacer el gesto.
JUNTOS = {2: 0.30, 3: 0.40, 5: 0.50}   # separación máxima entre las puntas que se juntan
SEPARADO = 0.55                        # distancia mínima de los dedos que NO participan

# Fotogramas seguidos que debe durar un gesto antes de actuar (evita falsos disparos
# mientras cierras la mano, que pasa por los otros gestos).
ESTABLE = {"mover": 2, "borrar": 6, "crear": 6}

LADO = 70
COLORES = [(66, 133, 244), (52, 168, 83), (251, 188, 5), (234, 67, 53), (171, 71, 188), (0, 172, 193)]
TEXTO_GESTO = {None: "", "mover": "MOVER", "borrar": "BORRAR", "crear": "CREAR"}
COLOR_GESTO = {"mover": (0, 200, 255), "borrar": (60, 60, 230), "crear": (80, 200, 80)}


# ---------------------------------------------------------------------------
# Gestos
# ---------------------------------------------------------------------------

def distancia(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def juntas(puntos, ids, umbral):
    return all(distancia(puntos[a], puntos[b]) < umbral
               for i, a in enumerate(ids) for b in ids[i + 1:])


def centro(puntos, ids):
    return (sum(puntos[i][0] for i in ids) / len(ids), sum(puntos[i][1] for i in ids) / len(ids))


def gesto(puntos):
    """Devuelve (nombre del gesto o None, puntas que participan, punto central)."""
    palma = max(distancia(puntos[MUNECA], puntos[BASE_MEDIO]), 1.0)

    def separados(ids, grupo):
        c = centro(puntos, grupo)
        return all(distancia(puntos[i], c) > SEPARADO * palma for i in ids)

    if juntas(puntos, PUNTAS, JUNTOS[5] * palma):
        grupo, nombre = PUNTAS, "crear"
    elif (juntas(puntos, (PULGAR, INDICE, MEDIO), JUNTOS[3] * palma)
          and separados((ANULAR, MENIQUE), (PULGAR, INDICE, MEDIO))):
        grupo, nombre = (PULGAR, INDICE, MEDIO), "borrar"
    elif (juntas(puntos, (PULGAR, INDICE), JUNTOS[2] * palma)
          and separados((MEDIO,), (PULGAR, INDICE))):
        grupo, nombre = (PULGAR, INDICE), "mover"
    else:
        return None, (), None
    return nombre, grupo, centro(puntos, grupo)


# ---------------------------------------------------------------------------
# Bloques
# ---------------------------------------------------------------------------

def bloque_en(bloques, punto, margen=25):
    """El bloque de más arriba (último dibujado) que contiene el punto, con algo de margen."""
    for b in reversed(bloques):
        mitad = LADO / 2 + margen
        if abs(b["x"] - punto[0]) <= mitad and abs(b["y"] - punto[1]) <= mitad:
            return b
    return None


def dibujar_bloques(vista, bloques, agarrado):
    capa = vista.copy()
    for b in bloques:
        x0, y0 = int(b["x"] - LADO / 2), int(b["y"] - LADO / 2)
        cv2.rectangle(capa, (x0, y0), (x0 + LADO, y0 + LADO), b["color"], -1)
    cv2.addWeighted(capa, 0.75, vista, 0.25, 0, vista)
    for b in bloques:
        x0, y0 = int(b["x"] - LADO / 2), int(b["y"] - LADO / 2)
        grosor, borde = (4, (255, 255, 255)) if b is agarrado else (2, (30, 30, 30))
        cv2.rectangle(vista, (x0, y0), (x0 + LADO, y0 + LADO), borde, grosor)


# ---------------------------------------------------------------------------
# Dibujo de la mano
# ---------------------------------------------------------------------------

def dibujar_mano(vista, puntos, grupo, nombre):
    for c in HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(vista, puntos[c.start], puntos[c.end], (230, 230, 230), 2, cv2.LINE_AA)
    for p in puntos:
        cv2.circle(vista, p, 4, (90, 90, 90), -1, cv2.LINE_AA)
    color = COLOR_GESTO.get(nombre, (255, 255, 255))
    # Línea entre las puntas que se están juntando.
    for a, b in zip(grupo, grupo[1:] + grupo[:1]) if len(grupo) > 2 else zip(grupo, grupo[1:]):
        cv2.line(vista, puntos[a], puntos[b], color, 3, cv2.LINE_AA)
    for i in PUNTAS:
        cv2.circle(vista, puntos[i], 9 if i in grupo else 7, color if i in grupo else (255, 120, 0), -1, cv2.LINE_AA)


def etiqueta(vista, texto, x, y, color=(40, 40, 40), escala=0.6):
    (tw, th), base = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, 2)
    cv2.rectangle(vista, (x, y - th - 8), (x + tw + 10, y + base), color, -1)
    cv2.putText(vista, texto, (x + 5, y - 4), cv2.FONT_HERSHEY_SIMPLEX, escala, (255, 255, 255), 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Programa
# ---------------------------------------------------------------------------

def abrir_camara(indice):
    cam = cv2.VideoCapture(indice, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(indice)
    if not cam.isOpened():
        cam = cv2.VideoCapture(indice)
    if not cam.isOpened():
        sys.exit(f"No se pudo abrir la cámara {indice}. Prueba con --camara 1")
    # Se usa la resolución propia de la cámara: forzar otra (p. ej. 1280x720) hace que
    # algunas webcams de portátil dejen de enviar imágenes.
    return cam


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camara", type=int, default=0, help="número de cámara (por defecto 0)")
    args = ap.parse_args()

    if not MODELO.exists():
        sys.exit("Falta el modelo de manos. Ejecuta primero: python descargar_modelos.py")
    detector = HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODELO)),
        running_mode=RunningMode.VIDEO, num_hands=1,
        min_hand_detection_confidence=0.6, min_tracking_confidence=0.5))
    cam = abrir_camara(args.camara)

    bloques, agarrado, desfase = [], None, (0, 0)
    candidato, cuenta, estable = None, 0, None
    listo = True            # se rearma al abrir la mano tras crear/borrar
    punto_suave = None
    fallos = 0
    aviso, aviso_hasta = "", 0.0
    t0, t_prev, fps = time.time(), time.time(), 0.0
    print("Pulgar+indice = mover, 3 dedos = borrar, 5 dedos = crear. C = limpiar, Q = salir.")

    while True:
        ok, frame = cam.read()
        if not ok:
            fallos += 1
            if fallos > 30:
                print("No llegan imágenes de la cámara. ¿La está usando otro programa? Prueba con --camara 1")
                break
            continue
        fallos = 0
        vista = cv2.flip(frame, 1)  # espejo: mueves la mano a la derecha y va a la derecha
        alto, ancho = vista.shape[:2]

        imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(vista, cv2.COLOR_BGR2RGB))
        resultado = detector.detect_for_video(imagen, int((time.time() - t0) * 1000))

        puntos, nombre, grupo, punto = None, None, (), None
        if resultado.hand_landmarks:
            puntos = [(int(p.x * ancho), int(p.y * alto)) for p in resultado.hand_landmarks[0]]
            nombre, grupo, punto = gesto(puntos)

        # Un gesto solo cuenta cuando se mantiene varios fotogramas seguidos.
        cuenta = cuenta + 1 if nombre == candidato else 1
        candidato = nombre
        if nombre is None or cuenta >= ESTABLE[nombre]:
            estable = nombre
        if estable is None:
            listo = True

        if punto is not None:
            punto_suave = punto if punto_suave is None else (
                0.5 * punto_suave[0] + 0.5 * punto[0], 0.5 * punto_suave[1] + 0.5 * punto[1])
        else:
            punto_suave = None

        # Acciones
        if estable == "mover" and punto_suave is not None:
            if agarrado is None:
                agarrado = bloque_en(bloques, punto_suave)
                if agarrado is not None:
                    desfase = (agarrado["x"] - punto_suave[0], agarrado["y"] - punto_suave[1])
                    bloques.remove(agarrado)
                    bloques.append(agarrado)  # al frente
            if agarrado is not None:
                agarrado["x"] = min(max(punto_suave[0] + desfase[0], LADO / 2), ancho - LADO / 2)
                agarrado["y"] = min(max(punto_suave[1] + desfase[1], LADO / 2), alto - LADO / 2)
        else:
            agarrado = None

        if estable == "crear" and listo and punto_suave is not None:
            bloques.append({"x": punto_suave[0], "y": punto_suave[1], "color": random.choice(COLORES)})
            listo = False
            aviso, aviso_hasta = "Bloque creado", time.time() + 1
        elif estable == "borrar" and listo and punto_suave is not None:
            b = bloque_en(bloques, punto_suave)
            if b is not None:
                bloques.remove(b)
                listo = False
                aviso, aviso_hasta = "Bloque borrado", time.time() + 1

        # Dibujo
        dibujar_bloques(vista, bloques, agarrado)
        if puntos is not None:
            dibujar_mano(vista, puntos, grupo, nombre)
        if punto_suave is not None and estable:
            cv2.circle(vista, (int(punto_suave[0]), int(punto_suave[1])), 14, COLOR_GESTO[estable], 2, cv2.LINE_AA)
            etiqueta(vista, TEXTO_GESTO[estable], int(punto_suave[0]) + 18, int(punto_suave[1]) - 18, COLOR_GESTO[estable])

        ahora = time.time()
        fps = 0.9 * fps + 0.1 / max(ahora - t_prev, 1e-3)
        t_prev = ahora
        etiqueta(vista, f"{len(bloques)} bloque(s) | {fps:.0f} fps | C limpiar  Q salir", 10, 26, escala=0.5)
        etiqueta(vista, "Pinza: mover | 3 dedos: borrar | 5 dedos: crear", 10, alto - 10, escala=0.5)
        if puntos is None:
            etiqueta(vista, "Muestra la mano a la camara", 10, 56, (50, 50, 200))
        if ahora < aviso_hasta:
            etiqueta(vista, aviso, 10, 56, (60, 140, 60))
        cv2.imshow("Bloques con la mano", vista)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), 27):
            break
        if tecla == ord("c"):
            bloques, agarrado = [], None
        if cv2.getWindowProperty("Bloques con la mano", cv2.WND_PROP_VISIBLE) < 1:
            break

    cam.release()
    cv2.destroyAllWindows()
    detector.close()


if __name__ == "__main__":
    main()
