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

## Reproducir el piloto I1

Con `data/olivetti.npz` y `data/lfw.npz` preparados, ejecuta desde la raíz del repositorio. El piloto usó CPU con dos hilos, semilla 42, una época por autoencoder y una época en cada trial base de la CNN 1D y la FCN-1D. Los tiempos se midieron en el commit `633782f`.

```sh
(
  set -e
  mkdir -p .local
  salida=$(mktemp -d .local/i1.XXXXXX)
  export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MKL_NUM_THREADS=2
  for base in olivetti lfw; do
    for encoder in cae cvae caae; do
      for d in 32 64; do
        python -m lab03.ejecutor --base "$base" --encoder "$encoder" --dimension "$d" \
          --epocas-encoder 1 --epocas-clasificador 1 --trials 1 --hilos 2 \
          --salida "$salida/$base-$encoder-d$d"
      done
    done
  done
  printf 'Resultados en %s\n' "$salida"
)
```

La ejecución original se guardó en `.local/i1-2026-12-13.99bQSn/`. Por ejemplo, `lfw-cvae-d64/metricas.json` contiene las métricas de esa representación, y los subdirectorios `cnn1d/` y `fcn1d/` contienen sus estudios y checkpoints. La descarga reúne los 12 directorios, los 36 checkpoints y el registro de ejecución. [Descargar el piloto completo](https://github.com/Gael-OC/DL-2026-02-L03/releases/download/piloto-i1-2026-12-13/piloto-i1-2026-12-13.tar.gz) · [Tiempos y métricas por combinación](docs/tiempos-piloto-i1.csv).

## Abrir la demo con los pesos del piloto

Prepara las dos bases y extrae el archivo del piloto en `.local/` desde la raíz del repositorio.

```sh
mkdir -p .local
tar -xzf piloto-i1-2026-12-13.tar.gz -C .local
python -m streamlit run lab03/app.py
```

La demo usa las fotos de VAL por defecto y busca los pesos en `.local/piloto-i1-2026-12-13/`. Para usar otra carpeta de corridas, indica su ruta en `LAB03_RESULTADOS`. La demo final puede seleccionar las fotos de TEST con `LAB03_PARTICION=test` una vez fijados los modelos de la evaluación final.

## Ejecutar la búsqueda de Optuna (G4)

Con ambas bases preparadas, ejecuta las 12 representaciones en una carpeta nueva. El ejecutor usa la semilla 42 y entrena con TRAIN y VAL. Cada representación genera dos estudios de 10 trials, con un máximo de 30 épocas por autoencoder y de 50 por trial.

```sh
(
  set -e
  mkdir -p .local
  salida=$(mktemp -d .local/g4.XXXXXX)
  for base in olivetti lfw; do
    for encoder in cae cvae caae; do
      for d in 32 64; do
        python -m lab03.ejecutor --base "$base" --encoder "$encoder" --dimension "$d" \
          --salida "$salida/$base-$encoder-d$d"
      done
    done
  done
  printf 'Resultados en %s\n' "$salida"
)
```

## Evaluar las configuraciones ganadoras y generar la evidencia (G5 y G6)

Desde la raíz, con ambas bases preparadas, pasa la selección de G4 al evaluador. Cada semilla conserva el mejor checkpoint de VAL y se evalúa en TEST. La carpeta de salida permite retomar las representaciones que falten con la misma selección y el mismo entorno.

```sh
salida=.local/evaluacion-final
python -m lab03.evaluacion --seleccion docs/configuraciones-g4.json --salida "$salida"
python -m lab03.evidencia --corrida "$salida"
```

El índice `evidencia/INDICE.md` enlaza las tablas, las figuras y el detalle de cada corrida. Para usar la demo con los pesos finales, ejecuta `LAB03_RESULTADOS="$salida/semilla-42" LAB03_PARTICION=test python -m streamlit run lab03/app.py`. [Prueba de paridad de la demo](docs/app-I2.md).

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
