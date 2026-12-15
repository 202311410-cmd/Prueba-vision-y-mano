"""Registra a una persona con la cámara: guarda varias fotos de su cara en rostros/<nombre>/.

Uso:
    python registrar.py "Ana"
    python registrar.py "Ana" --fotos 20 --camara 1

En la ventana: ESPACIO empieza a tomar fotos, Q o ESC sale.
Mientras se toman, mueve un poco la cabeza (de frente, algo a los lados, arriba y abajo).
"""
import argparse
import time

import cv2

from comun import (ROSTROS, abrir_camara, cargar_modelos, caja_espejo, detectar, etiqueta,
                   guardar_imagen)

VERDE, AMARILLO, ROJO = (60, 180, 60), (0, 170, 230), (50, 50, 220)


def recorte_con_margen(imagen, cara, margen=0.6, lado_max=400):
    """Recorta la cara con margen alrededor, para poder volver a detectarla al cargar la base."""
    alto, ancho = imagen.shape[:2]
    x, y, w, h = (int(v) for v in cara[:4])
    mx, my = int(w * margen), int(h * margen)
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(ancho, x + w + mx), min(alto, y + h + my)
    recorte = imagen[y0:y1, x0:x1]
    escala = lado_max / max(recorte.shape[:2])
    if escala < 1:
        recorte = cv2.resize(recorte, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    return recorte


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nombre", help="nombre de la persona (será el nombre de su carpeta)")
    ap.add_argument("--fotos", type=int, default=15, help="cuántas fotos tomar (por defecto 15)")
    ap.add_argument("--camara", type=int, default=0, help="número de cámara (por defecto 0)")
    args = ap.parse_args()

    carpeta = ROSTROS / args.nombre.strip()
    carpeta.mkdir(parents=True, exist_ok=True)
    ya = len(list(carpeta.glob("*.jpg")))
    detector, _ = cargar_modelos()
    cam = abrir_camara(args.camara)

    tomando, tomadas, ultima = False, 0, 0.0
    print(f"Registrando a {args.nombre} ({ya} fotos previas). ESPACIO = empezar, Q = salir.")

    while True:
        ok, frame = cam.read()
        if not ok:
            print("No llegan imágenes de la cámara.")
            break
        caras = detectar(detector, frame)
        vista = cv2.flip(frame, 1)
        ancho = frame.shape[1]

        if len(caras) == 1:
            color, aviso = (VERDE if tomando else AMARILLO), None
            ahora = time.time()
            if tomando and ahora - ultima > 0.35:
                nombre_archivo = carpeta / f"{time.strftime('%Y%m%d_%H%M%S')}_{tomadas:02d}.jpg"
                guardar_imagen(nombre_archivo, recorte_con_margen(frame, caras[0]))
                tomadas += 1
                ultima = ahora
        else:
            color = ROJO
            aviso = "No veo ninguna cara" if not caras else "Solo debe haber una cara"

        for cara in caras:
            x, y, w, h = caja_espejo(cara, ancho)
            cv2.rectangle(vista, (x, y), (x + w, y + h), color, 2)

        if tomando:
            texto = f"{args.nombre}: {tomadas}/{args.fotos}  (mueve un poco la cabeza)"
        else:
            texto = f"{args.nombre}: pulsa ESPACIO para empezar"
        etiqueta(vista, texto, 10, 34, (40, 40, 40))
        if aviso:
            etiqueta(vista, aviso, 10, 70, ROJO)
        cv2.imshow("Registrar rostro", vista)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), 27):
            break
        if tecla == ord(" "):
            tomando = True
        if tomadas >= args.fotos:
            break
        if cv2.getWindowProperty("Registrar rostro", cv2.WND_PROP_VISIBLE) < 1:
            break

    cam.release()
    cv2.destroyAllWindows()
    print(f"Guardadas {tomadas} fotos nuevas en {carpeta}")


if __name__ == "__main__":
    main()
