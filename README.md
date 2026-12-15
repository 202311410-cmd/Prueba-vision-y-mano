# reconocimiento_facial

Reconoce caras en vivo con la cámara del ordenador. Registras a cada persona con unas fotos, y el programa pone su nombre encima de su cara (o "Desconocido").

Usa dos modelos de [OpenCV Zoo](https://github.com/opencv/opencv_zoo), sin internet ni servicios externos:

- **YuNet**: encuentra las caras en la imagen.
- **SFace**: convierte cada cara en 128 números. Dos fotos de la misma persona dan números parecidos.

## Instalar (una vez)

```
pip install -r requirements.txt
python descargar_modelos.py
```

## Usar

**1. Registrar a una persona** (abre la cámara; pulsa ESPACIO y mueve un poco la cabeza):

```
python registrar.py "Ana"
```

Guarda 15 fotos en `rostros/Ana/`. También puedes copiar ahí fotos tuyas (una persona por foto). Más fotos, con distinta luz y ángulo, = mejor reconocimiento.

**2. Reconocer en vivo:**

```
python reconocer.py
```

- Verde: persona reconocida, con su **similitud** (de 0 a 1).
- Rojo: "Desconocido".
- **R** recarga las fotos de `rostros/` (tras registrar a alguien más), **Q** sale.

**En una foto:** `python reconocer.py --imagen grupo.jpg` (guarda `grupo_resultado.jpg`).

## Ajustes

| Opción | Para qué |
|---|---|
| `--camara 1` | Usar otra cámara (la 0 es la normal en este portátil) |
| `--umbral 0.45` | Más estricto: menos confusiones, pero más "Desconocido". Por defecto 0.363 |
| `--fotos 25` | En `registrar.py`, cuántas fotos tomar |

## Archivos

| Archivo | Qué hace |
|---|---|
| `comun.py` | Carga los modelos, detecta, alinea y compara caras |
| `registrar.py` | Toma fotos de una persona con la cámara |
| `reconocer.py` | Reconoce en vivo o en una foto |
| `descargar_modelos.py` | Descarga los modelos a `modelos/` |

## Privacidad

Las fotos de `rostros/` son datos personales: no se suben a git (`.gitignore`). Registra solo a personas que te hayan dado permiso.

## Límites

- Funciona mejor de frente y con buena luz. De perfil, a contraluz o con mascarilla falla más.
- Una foto o pantalla con la cara de alguien también se reconoce: **no sirve como sistema de seguridad** (no detecta si es una persona real).
- En pantalla los nombres se muestran sin tildes ni ñ (limitación de OpenCV); en las carpetas sí puedes usarlas.
