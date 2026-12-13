# DL-2026-02-L03

Laboratorio 03 de Deep Learning · Codificación y reconocimiento de rostros

El [plan de trabajo](PLAN_LABORATORIO.md) contiene el reparto, las dependencias, el protocolo de experimentos y la lista de entregables.

La [guía de arranque](docs/guia-de-arranque.md) reúne las pruebas de ejemplo para comenzar con los clasificadores y la interfaz.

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
