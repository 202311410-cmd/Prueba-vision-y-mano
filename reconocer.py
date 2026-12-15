"""Reconoce en vivo las caras registradas en rostros/.

Uso:
    python reconocer.py                    cámara 0
    python reconocer.py --camara 1         otra cámara
    python reconocer.py --imagen foto.jpg  en una foto (guarda foto_resultado.jpg)
    python reconocer.py --umbral 0.45      más estricto (menos confusiones, más "Desconocido")

En la ventana: R recarga las fotos de rostros/, Q o ESC sale.
"""
import argparse
from pathlib import Path
import time

import cv2

from comun import (UMBRAL, abrir_camara, cargar_base, cargar_modelos, caja_espejo, descriptor,
                   detectar, etiqueta, guardar_imagen, identificar, leer_imagen)

VERDE, ROJO = (60, 180, 60), (50, 50, 220)


def analizar(imagen, detector, reconocedor, nombres, base, umbral):
    """Devuelve [(cara, nombre o None, similitud)] para cada cara de la imagen."""
    resultados = []
    for cara in detectar(detector, imagen):
        nombre, similitud = identificar(descriptor(reconocedor, imagen, cara), nombres, base, umbral)
        resultados.append((cara, nombre, similitud))
    return resultados


def dibujar(vista, resultados, espejo):
    ancho = vista.shape[1]
    for cara, nombre, similitud in resultados:
        if espejo:
            x, y, w, h = caja_espejo(cara, ancho)
        else:
            x, y, w, h = (int(v) for v in cara[:4])
        color = VERDE if nombre else ROJO
        cv2.rectangle(vista, (x, y), (x + w, y + h), color, 2)
        etiqueta(vista, f"{nombre or 'Desconocido'} {similitud:.2f}", x, y, color)


def modo_imagen(ruta, detector, reconocedor, nombres, base, umbral):
    imagen = leer_imagen(ruta)
    if imagen is None:
        raise SystemExit(f"No puedo abrir la imagen {ruta}")
    resultados = analizar(imagen, detector, reconocedor, nombres, base, umbral)
    if not resultados:
        print("No se encontró ninguna cara.")
    for _, nombre, similitud in resultados:
        print(f"  {nombre or 'Desconocido'}  (similitud {similitud:.3f})")
    dibujar(imagen, resultados, espejo=False)
    salida = Path(ruta).with_name(Path(ruta).stem + "_resultado.jpg")
    guardar_imagen(salida, imagen)
    print(f"Resultado guardado en {salida}")


def modo_camara(indice, detector, reconocedor, nombres, base, umbral):
    cam = abrir_camara(indice)
    t_prev, fps = time.time(), 0.0
    print("R = recargar rostros, Q = salir.")
    while True:
        ok, frame = cam.read()
        if not ok:
            print("No llegan imágenes de la cámara.")
            break
        resultados = analizar(frame, detector, reconocedor, nombres, base, umbral)
        vista = cv2.flip(frame, 1)
        dibujar(vista, resultados, espejo=True)

        ahora = time.time()
        fps = 0.9 * fps + 0.1 * (1 / max(ahora - t_prev, 1e-3))
        t_prev = ahora
        personas = len(set(nombres))
        etiqueta(vista, f"{personas} persona(s) registradas  |  {fps:.0f} fps  |  R recargar  Q salir",
                 10, 30, (40, 40, 40))
        cv2.imshow("Reconocimiento facial", vista)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), 27):
            break
        if tecla == ord("r"):
            print("Recargando rostros...")
            nombres, base = cargar_base(detector, reconocedor)
        if cv2.getWindowProperty("Reconocimiento facial", cv2.WND_PROP_VISIBLE) < 1:
            break
    cam.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camara", type=int, default=0, help="número de cámara (por defecto 0)")
    ap.add_argument("--imagen", help="reconocer en una foto en vez de la cámara")
    ap.add_argument("--umbral", type=float, default=UMBRAL, help=f"similitud mínima (por defecto {UMBRAL})")
    args = ap.parse_args()

    detector, reconocedor = cargar_modelos()
    print("Cargando rostros registrados...")
    nombres, base = cargar_base(detector, reconocedor)
    if not nombres:
        print("Aún no hay nadie registrado: todas las caras saldrán como Desconocido.")
        print('Registra a alguien con: python registrar.py "Nombre"')

    if args.imagen:
        modo_imagen(args.imagen, detector, reconocedor, nombres, base, args.umbral)
    else:
        modo_camara(args.camara, detector, reconocedor, nombres, base, args.umbral)


if __name__ == "__main__":
    main()
