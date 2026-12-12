# DL-2026-02-L03

Laboratorio 03 de Deep Learning · Codificación y reconocimiento de rostros

El [plan de trabajo](PLAN_LABORATORIO.md) contiene el reparto, las dependencias, el protocolo de experimentos y la lista de entregables.

La [guía de arranque](docs/guia-de-arranque.md) reúne las pruebas de ejemplo para comenzar con los clasificadores y la interfaz.

## Crear el entorno de conda
```sh
conda env create -f environment.yml
conda activate dl-lab03
```

## Salida de lab03/test-j1.py:
d=32 | tipo=cnn1d | logits=(4, 5) | loss=1.5839 | params=6805
d=32 | tipo=fcn1d | logits=(4, 5) | loss=1.6378 | params=4421
d=64 | tipo=cnn1d | logits=(4, 5) | loss=1.8132 | params=11925
d=64 | tipo=fcn1d | logits=(4, 5) | loss=1.6744 | params=4421

## Justificación técnica breve de esta rama (canales, kernels y parámetros)
- Canales y kernels en cnn1d:
Con width=16 y kernel=3 (y padding=1), la primera convolución analiza ventanas locales de 3 coordenadas latentes generando 16 mapas de características, y la segunda pasa de 16 a 32 (2 * width) canales manteniendo la longitud d (32 o 64) para conservar la posición de cada coordenada antes de Flatten. El Dropout(0.2) tras Flatten ayuda a reducir el sobreajuste en la proyección lineal final hacia C clases.
- Canales y kernels en fcn1d (tsai):
Con width=16, layers=[16, 32, 16] y kss=[7, 5, 3], la red combina un campo receptivo inicial más amplio (7) con refugios progresivamente más locales (5 y 3) y agrupamiento global antes de la salida, de modo que el número de parámetros no cambia al pasar de d=32 a d=64, a diferencia de cnn1d donde la capa Linear(2 * width * d, C) sí escala con d.   