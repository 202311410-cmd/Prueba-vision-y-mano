# Bloques con la mano

Detecta tu mano con la cámara, dibuja las líneas de los dedos y te deja **crear, mover y borrar bloques** juntando las puntas de los dedos. Usa el modelo de manos de [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) y funciona sin internet (solo hace falta internet para descargar el modelo).

## Instalar (una vez)

```
pip install -r requirements.txt
python descargar_modelos.py
```

## Usar

```
python manos.py
```

| Gesto (juntar las puntas) | Qué hace |
|---|---|
| Pulgar + índice (pinza) | Agarra el bloque que tienes debajo y lo mueve mientras mantienes la pinza |
| Pulgar + índice + medio | Borra el bloque que tienes debajo |
| Los 5 dedos | Crea un bloque nuevo en ese punto |

- Después de crear o borrar un bloque, **abre la mano** antes de hacer el siguiente gesto.
- Teclas: **C** borra todos los bloques, **Q** o ESC sale.
- `--camara 1` usa otra cámara.

## Ajustes

Al principio de `manos.py`:

- `JUNTOS`: cuánto deben acercarse las puntas para que cuente el gesto. Súbelo si te cuesta que lo detecte y bájalo si se activa sin querer.
- `SEPARADO`: cuánto deben alejarse los dedos que no forman parte del gesto.
- `ESTABLE`: cuántos fotogramas seguidos debe durar un gesto antes de actuar.
- `LADO`: tamaño de los bloques en píxeles.

## Archivos

| Archivo | Qué hace |
|---|---|
| `manos.py` | El programa: detecta la mano, reconoce los gestos y maneja los bloques |
| `descargar_modelos.py` | Descarga `hand_landmarker.task` a `modelos/` |
