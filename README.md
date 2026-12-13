# DL-2026-02-L03

Laboratorio 03 de Deep Learning · Codificación y reconocimiento de rostros

El [plan de trabajo](PLAN_LABORATORIO.md) contiene el reparto, las dependencias, el protocolo de experimentos y la lista de entregables.

La [guía de arranque](docs/guia-de-arranque.md) reúne las pruebas de ejemplo para comenzar con los clasificadores y la interfaz.

## Crear el entorno de conda
```sh
conda env create -f environment.yml
conda activate dl-lab03
```

## Preparar Olivetti y LFW

Desde la raíz del repositorio, instala las dependencias y ejecuta la preparación.

```sh
python -m pip install -r requirements.txt
python -m lab03.data
```

El comando usa los cargadores de scikit-learn. Para preparar las bases sin conexión con los archivos originales, ejecuta `python -m lab03.data --archivo-olivetti olivettifaces.mat --archivo-lfw lfw-funneled.tgz`.

Los JSON de `data/` registran los conteos por identidad, el mapa de etiquetas y la selección de LFW. Cada NPZ local guarda las imágenes `x`, las etiquetas `y`, los nombres `classes`, los identificadores en el cargador `sample_ids` y los índices globales `train`, `val` y `test`, que apuntan a las filas de `x` e `y`.

## Probar el ejecutor

Desde la raíz del repositorio, ejecuta una corrida breve con imágenes sintéticas y un clasificador lineal de prueba.

```sh
python -m lab03.ejecutor --base sintetica --encoder cvae --dimension 64 --salida .local/prueba-g3
```

Usa una carpeta nueva para cada corrida. El ejecutor guarda la configuración, el checkpoint del encoder, las estadísticas de TRAIN y las métricas de VAL. Cada clasificador guarda además su estudio SQLite, el CSV de trials y los checkpoints. Con los clasificadores de J1 integrados y los NPZ preparados, `--base olivetti` y `--base lfw` ejecutan ambos clasificadores por defecto para la representación elegida.

## Salida de las pruebas de J1

```text
d=32 | tipo=cnn1d | logits=(4, 5) | loss=1.5839 | params=6805
d=32 | tipo=fcn1d | logits=(4, 5) | loss=1.6378 | params=4421
d=64 | tipo=cnn1d | logits=(4, 5) | loss=1.8132 | params=11925
d=64 | tipo=fcn1d | logits=(4, 5) | loss=1.6744 | params=4421
```

## Justificación técnica breve de esta rama (canales, kernels y parámetros)
- Canales y kernels en cnn1d:
Con width=16 y kernel=3 (y padding=1), la primera convolución analiza ventanas locales de 3 coordenadas latentes generando 16 mapas de características, y la segunda pasa de 16 a 32 (2 * width) canales manteniendo la longitud d (32 o 64) para conservar la posición de cada coordenada antes de Flatten. El Dropout(0.2) tras Flatten ayuda a reducir el sobreajuste en la proyección lineal final hacia C clases.
- Canales y kernels en fcn1d (tsai):
Con width=16, layers=[16, 32, 16] y kss=[7, 5, 3], la red combina un campo receptivo inicial más amplio (7) con refugios progresivamente más locales (5 y 3) y agrupamiento global antes de la salida, de modo que el número de parámetros no cambia al pasar de d=32 a d=64, a diferencia de cnn1d donde la capa Linear(2 * width * d, C) sí escala con d.
