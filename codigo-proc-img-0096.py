## MARTINEZ MONRREAL SAMUEL NC 0096 NL 39
import cv2
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. RUTAS DEL PROYECTO
# --------------------------------------------------

CARPETA_PROYECTO = Path(__file__).resolve().parent

CARPETA_IMAGENES = CARPETA_PROYECTO / "imagenes-originales"

CARPETA_RESULTADOS = CARPETA_PROYECTO / "resultados-img-0096"

RUTA_ORIGINAL = CARPETA_IMAGENES / "imagen-principal-0096.jpg"

RUTA_SECUNDARIA = CARPETA_IMAGENES / "imagen-secundaria-0096.jpg"

# Crear carpeta de resultados
CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LEER LAS IMAGENES
# --------------------------------------------------

imagen = cv2.imread(str(RUTA_ORIGINAL))
imagen_b = cv2.imread(str(RUTA_SECUNDARIA))

if imagen is None:
    raise FileNotFoundError(f"No se encontro: {RUTA_ORIGINAL}")

if imagen_b is None:
    raise FileNotFoundError(f"No se encontro: {RUTA_SECUNDARIA}")

alto, ancho = imagen.shape[:2]

# Ajustar la segunda imagen al tamaño de la principal
imagen_b = cv2.resize(imagen_b, (ancho, alto))

print("Imagen principal leida correctamente")
print("Imagen secundaria leida correctamente")
print("Ancho:", ancho)
print("Alto:", alto)


# --------------------------------------------------
# 3. FUNCION PARA GUARDAR Y MOSTRAR
# --------------------------------------------------

def guardar_mostrar(nombre, resultado):

    ruta = CARPETA_RESULTADOS / nombre

    cv2.imwrite(str(ruta), resultado)

    print("Imagen guardada:", nombre)

    cv2.imshow(nombre, resultado)

    cv2.waitKey(0)

    cv2.destroyAllWindows()


# Imagen original
guardar_mostrar("00-imagen-original-0096.jpg", imagen)


# --------------------------------------------------
# 4. TRASLACION
# --------------------------------------------------

matriz_traslacion = np.float32([
    [1, 0, 100],
    [0, 1, 50]
])

imagen_trasladada = cv2.warpAffine(
    imagen,
    matriz_traslacion,
    (ancho, alto)
)

guardar_mostrar("01-traslacion-0096.jpg", imagen_trasladada)


# --------------------------------------------------
# 5. ROTACION
# --------------------------------------------------

centro = (ancho // 2, alto // 2)

for angulo in [30, 45, 75]:

    matriz_rotacion = cv2.getRotationMatrix2D(
        centro,
        angulo,
        1.0
    )

    imagen_rotada = cv2.warpAffine(
        imagen,
        matriz_rotacion,
        (ancho, alto)
    )

    guardar_mostrar(
        f"02-rotacion-{angulo}-grados-0096.jpg",
        imagen_rotada
    )


# --------------------------------------------------
# 6. VOLTEO HORIZONTAL Y VERTICAL
# --------------------------------------------------

imagen_horizontal = cv2.flip(imagen, 1)

guardar_mostrar(
    "03-volteo-horizontal-0096.jpg",
    imagen_horizontal
)

imagen_vertical = cv2.flip(imagen, 0)

guardar_mostrar(
    "04-volteo-vertical-0096.jpg",
    imagen_vertical
)


# --------------------------------------------------
# 7. CIZALLAMIENTO
# --------------------------------------------------

factor_horizontal = 0.3

matriz_cizallamiento_h = np.float32([
    [1, factor_horizontal, 0],
    [0, 1, 0]
])

imagen_cizallada_h = cv2.warpAffine(
    imagen,
    matriz_cizallamiento_h,
    (ancho, alto)
)

guardar_mostrar(
    "05-cizallamiento-horizontal-0096.jpg",
    imagen_cizallada_h
)


factor_vertical = 0.3

matriz_cizallamiento_v = np.float32([
    [1, 0, 0],
    [factor_vertical, 1, 0]
])

imagen_cizallada_v = cv2.warpAffine(
    imagen,
    matriz_cizallamiento_v,
    (ancho, alto)
)

guardar_mostrar(
    "06-cizallamiento-vertical-0096.jpg",
    imagen_cizallada_v
)


# --------------------------------------------------
# 8. ESCALADO
# --------------------------------------------------

imagen_acercada = cv2.resize(
    imagen,
    None,
    fx=1.5,
    fy=1.5,
    interpolation=cv2.INTER_LINEAR
)

guardar_mostrar(
    "07-escalado-acercar-0096.jpg",
    imagen_acercada
)


imagen_alejada = cv2.resize(
    imagen,
    None,
    fx=0.5,
    fy=0.5,
    interpolation=cv2.INTER_AREA
)

guardar_mostrar(
    "08-escalado-alejar-0096.jpg",
    imagen_alejada
)


# --------------------------------------------------
# 9. ARITMETICA DE IMAGENES
# --------------------------------------------------

# SUMA
suma = cv2.add(imagen, imagen_b)

guardar_mostrar("09-suma-0096.jpg", suma)


# RESTA
resta = cv2.subtract(imagen, imagen_b)

guardar_mostrar("10-resta-0096.jpg", resta)


# MULTIPLICACION
multiplicacion = cv2.multiply(
    imagen,
    imagen_b,
    scale=1.0 / 255.0
)

guardar_mostrar("11-multiplicacion-0096.jpg", multiplicacion)


# DIVISION
divisor = np.where(
    imagen_b == 0,
    1,
    imagen_b
).astype(np.uint8)

division = cv2.divide(
    imagen,
    divisor,
    scale=255.0
)

guardar_mostrar("12-division-0096.jpg", division)


# --------------------------------------------------
# 10. ENMASCARAMIENTO
# --------------------------------------------------

mascara = np.zeros((alto, ancho), dtype=np.uint8)

centro_mascara = (ancho // 2, alto // 2)

radio = min(ancho, alto) // 4

cv2.circle(
    mascara,
    centro_mascara,
    radio,
    255,
    -1
)

imagen_enmascarada = cv2.bitwise_and(
    imagen,
    imagen,
    mask=mascara
)

guardar_mostrar(
    "13-enmascaramiento-0096.jpg",
    imagen_enmascarada
)


# --------------------------------------------------
# 11. FUSION DE IMAGENES
# --------------------------------------------------

imagen_fusionada = cv2.addWeighted(
    imagen,
    0.6,
    imagen_b,
    0.4,
    0
)

guardar_mostrar("14-fusion-0096.jpg", imagen_fusionada)


# --------------------------------------------------
# 12. FINALIZAR
# --------------------------------------------------

print("\nPRACTICA TERMINADA")

print("Todos los resultados se guardaron en:")

print(CARPETA_RESULTADOS)
print("## MARTINEZ MONRREAL SAMUEL NC 0096 NL 39")