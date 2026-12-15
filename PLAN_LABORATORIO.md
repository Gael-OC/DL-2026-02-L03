# Plan de trabajo · Laboratorio 03 de Deep Learning

**Gael Ortega y Johan Piñones.** La entrega es el **18 de diciembre de 2026**. La revisión interna será el **17 de diciembre a las 20:00**, hora de Santiago.

El objetivo es comparar tres autoencoders y dos clasificadores de identidad en Olivetti y LFW y demostrar el flujo en una interfaz web. El equipo entregará el código Python en ZIP con README, el informe en PDF y un video de 10 minutos.

## 1. Tablero de tareas

Cada fila indica si hay dependencias y cuáles son. Las fechas son metas internas. Una tarea pasa de pendiente a en curso al iniciarla y a revisión cuando su evidencia está disponible. El responsable registra el siguiente paso o el bloqueo concreto.

| Ficha | Responsable | Fecha | Depende de | Estado | Entregable y criterio de cierre |
|---|---|---|---|---|---|
| G1. Preparar datos y particiones | Gael | 11 dic. | Ninguna | Completada | Datos e índices generados con semilla 42. Todas las identidades están presentes en TRAIN, VAL y TEST, sin fotos compartidas. Evidencia en [Olivetti](data/olivetti.json) y [LFW](data/lfw.json). |
| G2. Implementar CAE, CVAE y CAAE | Gael | 12 dic. | Ninguna | Completada | Las tres familias pasaron las [pruebas sintéticas](lab03/test_autoencoders.py) de pérdidas, gradientes, formas de 32 y 64 y recarga de pesos. |
| G3. Implementar el ejecutor | Gael | 12 dic. | Ninguna | Completada | El ejecutor pasó las [pruebas sintéticas](lab03/test_ejecutor.py) de entrenamiento, extracción, normalización con TRAIN, búsqueda Optuna y exportación con un clasificador de prueba. |
| J1. Implementar CNN propia y FCN-1D | Johan | 11 dic. | Ninguna | Completada | Entregar la CNN propia y el adaptador a la FCN de tsai según la interfaz de la sección 2. Probar un paso de entrenamiento con lotes sintéticos de 32 y 64 componentes y justificar canales, kernels y parámetros. |
| J2. Implementar la interfaz web | Johan | 13 dic. | Ninguna | Completada | Interfaz Streamlit verificada con datos simulados en los modos normal, catálogo vacío y error de inferencia. |
| I1. Unir código y ejecutar el piloto | Ambos | 12 dic. | G1, G2, G3 y J1 | Completada | Piloto del 13 dic. con 12 representaciones y 24 trials base completados en TRAIN y VAL. [Tiempos y métricas del piloto](docs/tiempos-piloto-i1.csv). |
| G4. Ejecutar los estudios Optuna | Gael | 14 dic. | I1 | Completada | 24 estudios cerrados con 240 trials registrados. [Comparación del trial base y el ganador de cada estudio](docs/resultados-g4.csv). |
| I2. Conectar y verificar la web | Ambos | 14 dic. | J2 e I1 | Completada | Paridad con el ejecutor verificada en las 24 combinaciones del piloto. La interfaz mostró la foto, la reconstrucción y la predicción en ambas bases con fotos de VAL. [Abrir la demo](README.md#abrir-la-demo-con-los-pesos-del-piloto). |
| G5. Evaluar con tres semillas | Gael | 15 dic. | G4 | Completada | 72 evaluaciones en TEST con semillas 42, 123 y 2026. [Resultados agregados](docs/resultados-test.csv). |
| G6. Preparar evidencia para el informe | Gael | 15 dic. | G5 | Completada | Tablas, figuras e índice de corridas guardados en `.local/g5-2026-12-15.13SywH/evidencia/`. |
| G7. Redactar el informe | Gael | 16–17 dic. | G6 | Pendiente | PDF en el formato del curso, cotejado con las tablas y figuras finales. |
| G8. Grabar el video | Gael | 16–17 dic. | G6 e I2 | Pendiente | Video de 10 minutos con método, resultados y demostración. |
| F1. Revisar la entrega | Ambos | 17 dic., 20:00 | G7, G8 e I2 | Pendiente | ZIP probado desde una carpeta limpia. Verificar que el código, el PDF y el video correspondan a los mismos resultados. |
| F2. Entregar | Gael | 18 dic. | F1 | Pendiente | Subir el PDF, el ZIP y el video y verificar su recepción. |

## 2. Trabajo en paralelo

- **Gael** trabaja en `lab03/pipeline` y mantiene los módulos de datos, autoencoders, entrenamiento, Optuna, evaluación e inferencia. Puede iniciar G1, G2 y G3 desde el primer día. G2 y G3 se comprueban primero con datos de prueba.
- **Johan** implementa los clasificadores en `lab03/clasificadores.py` desde `lab03/clasificadores` y la interfaz en `lab03/app.py` desde `lab03/demo`. Puede iniciar J1 y J2 desde el primer día. Para J1 usa códigos sintéticos y para J2 usa funciones de prueba con los formatos definidos abajo.
- El 12 se unen datos, autoencoders, ejecutor y clasificadores. La web se integra en I2 cuando estén listos J2 e I1.
- Si J1 se atrasa, Gael puede seguir validando el ejecutor con el clasificador de prueba. El piloto real y Optuna dependen de los modelos de J1. Si J2 se atrasa, las corridas pueden avanzar y la integración web se retoma al cerrar esa ficha.

### Interfaces definidas para la implementación

#### Datos y clasificadores

- Los datos entregan imágenes grises `float32` en `[0,1]` con forma `[B,1,64,64]`. Las etiquetas son `int64` en `0..C-1`, con `C` igual a la cantidad de identidades. Guardar el mapa de etiquetas y los índices globales del conjunto preparado.
- El encoder entrega códigos `[B,d]`, con `d` igual a 32 o 64. El ejecutor normaliza cada coordenada con estadísticas de TRAIN y agrega el eje de canal para entregar códigos `float32` de forma `[B,1,d]`.
- `lab03/clasificadores.py` exporta `crear_clasificador(tipo, d, C, params)`. Acepta `cnn1d` o `fcn1d` como `tipo` y devuelve un `torch.nn.Module` nuevo. El modelo recibe `[B,1,d]` y devuelve logits `[B,C]`. El ejecutor usa esos logits con entropía cruzada y se encarga del dispositivo, el optimizador y los lotes.

| `tipo` | Claves de `params` y valores |
|---|---|
| `cnn1d` | `width` en 16 o 32, `kernel` en 3 o 5 y `dropout` en `0.0`, `0.2` o `0.4`. `width` indica los canales de la primera convolución. |
| `fcn1d` | `width` en 16 o 32. Pasar `c_in=1`, `c_out=C`, capas `[width, 2*width, width]` y kernels `[7, 5, 3]` a la FCN de tsai. |

En J1, usar `B=4`, `C=5` y ambas dimensiones para comprobar la forma de los logits y ejecutar un paso de entrenamiento por modelo. La configuración de prueba usa `width=16` para ambos, con `kernel=3` y `dropout=0.2` para la CNN.

#### Inferencia y web

- `lab03/inferencia.py` exporta `catalogo()`. Devuelve un diccionario cuya clave `modelos` contiene una lista de combinaciones disponibles con los campos `base`, `encoder`, `d` y `clasificador`. La clave `fotos` mapea cada base a una lista de índices enteros del conjunto preparado. Las bases son `olivetti` y `lfw`. Los encoders son `cae`, `cvae` y `caae`. La demo final ofrece fotos de TEST con pesos de semilla 42.
- `predecir(base, encoder, d, clasificador, indice)` usa los pesos y las estadísticas de TRAIN guardados. Toma el argmax de los logits y devuelve un diccionario con cuatro campos. `original` y `reconstruccion` son arrays NumPy `float32` de forma `[64,64]` en `[0,1]`. `identidad_real` e `identidad_predicha` son cadenas del mapa de etiquetas. Una combinación o foto fuera del catálogo produce `ValueError`. Un artefacto faltante produce `FileNotFoundError`.
- `lab03/app.py` define `mostrar_app(catalogo, predecir)`. En J2, pasar funciones de prueba. Al iniciar con `python -m streamlit run lab03/app.py` desde la raíz, importar las funciones reales desde `lab03/inferencia.py` y pasarlas a esa misma pantalla. Filtrar los selectores en orden de base, encoder, dimensión, clasificador y foto. Mostrar un mensaje si `modelos` está vacío y presentar los errores de inferencia en pantalla.

Para J2, usar este catálogo de prueba y una respuesta con dos imágenes sintéticas de 64 × 64 y dos etiquetas de ejemplo.

```json
{
  "modelos": [{"base": "olivetti", "encoder": "cae", "d": 32, "clasificador": "cnn1d"}],
  "fotos": {"olivetti": [0, 1]}
}
```

## 3. Protocolo antes de entrenar

1. **Material inicial.** Usar el notebook adjunto como guía del CAE y de la búsqueda de ejemplo. El JSON es una copia del notebook. Las fotos se obtienen con los cargadores públicos. [Olivetti](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html) · [LFW](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_lfw_people.html)
2. **Selección y particiones.** Olivetti aporta 400 fotos de 40 personas. Para LFW, reconstruir la selección siguiendo la guía anterior de Machine Learning sobre rostros. Usar *funneled*, exigir al menos 20 fotos por persona y conservar hasta 50 identidades, ordenadas por frecuencia con desempate alfabético. Guardar la selección y convertir las fotos a gris de 64 × 64. Con semilla 42, separar 25 % para TEST y 20 % del resto para VAL, aproximadamente 60/15/25. Comprobar que las fotos de las particiones sean distintas y que las tres contengan todas las identidades. Compartir exactamente los mismos índices entre métodos.
3. **Autoencoders.** Compartir un tronco convolucional y comparar CAE, CVAE y CAAE con códigos de 32 y 64. Usar como presupuesto inicial Adam, batch 32, hasta 30 épocas y parada tras 10 épocas sin mejorar MSE de VAL. CAE usa reconstrucción. CVAE incorpora KL con `β=0,1` y entrega la media latente para reconocimiento. CAAE alterna reconstrucción, entrenamiento del discriminador y regularización del encoder con `λ=0,1` como punto de partida. Fijar y registrar la configuración de cada familia usando TRAIN y VAL antes de Optuna.
4. **Clasificadores.** Congelar el encoder y calcular media y desviación de cada coordenada de `z` con TRAIN. Usar los mismos códigos y etiquetas con CNN 1D propia y FCN-1D de tsai. La CNN puede conservar la posición con `Flatten`. La FCN usa los kernels 7, 5 y 3 y promedio global. [FCN de tsai](https://timeseriesai.github.io/tsai/models.fcn.html)
5. **Búsqueda.** Dos bases × tres encoders × dos dimensiones × dos clasificadores dan 24 estudios. Cada uno usa 10 trials, con un trial base incluido, semilla 42 y los rangos de la diapositiva 66. Entrenar hasta 50 épocas, guardar la mejor por macro-F1 de VAL y usar la poda de la pauta tras tres trials y diez épocas, con revisión cada cinco. Para elegir la configuración ganadora, comparar el macro-F1 de VAL de los trials completados. En un empate, elegir el trial de número menor. Guardar SQLite, CSV, estados y checkpoints. El piloto trabaja dentro de TRAIN y VAL.
6. **Evaluación final.** Sellar las configuraciones ganadoras antes de abrir TEST. Reentrenar con semillas 42, 123 y 2026. Por base, dimensión, método y semilla, ambos clasificadores comparten el encoder. Evaluar TEST una vez por ejecución final y guardar las 72 evaluaciones y sus tiempos.
7. **Cómputo.** Partir en CPU local. Medir el 12 los tiempos por época de los encoders y de los clasificadores con LFW. Si la proyección excede el 15 al mediodía, verificar el acceso al servidor del curso y trasladar primero LFW. Registrar equipo, hilos y versiones.

## 4. Evidencia y cierre

### Piloto I1 · 13 de diciembre de 2026

Se ejecutó el commit `633782f` con semilla 42, una época por autoencoder y una época por clasificador en cada trial base. Olivetti usó 240 imágenes de TRAIN y 60 de VAL. LFW usó 1663 de TRAIN y 416 de VAL. Los dos clasificadores compartieron el encoder y la normalización calculada con TRAIN en cada representación.

La prueba usó un MacBook Air con CPU Apple M2, 24 GB de memoria, macOS 27.2.1 y dos hilos de PyTorch. Versiones del entorno `Python 3.10.21`, `torch 2.14.0`, `tsai 1.0.1`, `optuna 5.1.0`, `numpy 2.2.6` y `scikit-learn 1.7.2`.

Los tiempos de ajuste incluyen la validación de cada época. Al extrapolarlos a 30 épocas por encoder y 10 trials de hasta 50 épocas por estudio, el tiempo de cómputo estimado para G4 es de unos 34 minutos antes de añadir la inicialización y la escritura de artefactos. [Mediciones por combinación](docs/tiempos-piloto-i1.csv).

### Búsqueda G4 · 14 de diciembre de 2026

La corrida con semilla 42 terminó con 186 trials completados, 54 podados y 0 fallidos. Se ejecutó en CPU con dos procesos de dos hilos y tomó 19 min 33 s de cómputo medido. Se recargaron los 24 checkpoints ganadores y se reprodujeron sus métricas de VAL. Las rutas de la tabla son relativas a `.local/g4-2026-12-14.KTUrNr/`, donde quedaron las bases de Optuna, los checkpoints y los códigos normalizados de TRAIN y VAL con etiquetas e índices. La evaluación final usa las [configuraciones ganadoras de G4](docs/configuraciones-g4.json).

### Evaluación final G5 y evidencia G6 · 15 de diciembre de 2026

Se reentrenaron 36 encoders y 72 clasificadores en CPU. Cada par CNN y FCN compartió el encoder y las fotos de TEST de su corrida. La selección se congeló antes de evaluar y cada red conservó el mejor checkpoint de VAL. La corrida tomó 24 min 48 s con tres procesos de dos hilos.

El índice `evidencia/INDICE.md` reúne los resultados por semilla, los resúmenes de reconocimiento y reconstrucción, la comparación pareada entre clasificadores y 50 figuras. Los resúmenes usan media y desviación estándar muestral.

### Cotejo con la pauta del profesor

| Diapositivas | Requisito | Verificación |
|---|---|---|
| 12–16 | Preparar las bases y compartir las particiones entre modelos | Regeneramos los datos desde los archivos originales con resultados idénticos. Olivetti quedó en 240/60/100 fotos y LFW en 1663/416/694 para TRAIN/VAL/TEST. Todas las identidades están en las tres particiones. Confirmamos que no hay índices compartidos ni imágenes idénticas entre particiones. |
| 61–74 | Entrenar todas las combinaciones, seleccionar en VAL y evaluar en TEST | Se cotejaron los 240 trials con SQLite y se verificaron las 72 evaluaciones finales. Los CSV de G4 registran explícitamente la semilla y el mejor macro-F1 de VAL por trial. Las 54 podas ocurrieron en las épocas de control de la pauta. |
| 75–76 | Entregar evidencia de calidad y costo y demostrar la inferencia | Hay métricas, matrices de confusión, error por píxel, PCA de TRAIN, reconstrucciones, tiempos, parámetros y registro del equipo. Una copia limpia del código cargó los 24 modelos de la semilla 42 con los datos y pesos preparados. La demo pasó la prueba de predicción y reconstrucción. |
| 78 | Entregar PDF, código operativo en ZIP con README y video de 10 minutos | Quedan pendientes los tres entregables finales. |

Para LFW se reprodujo la regla del Laboratorio 02 de Machine Learning. Se filtraron las identidades con al menos 20 fotos y se tomaron las 50 más frecuentes. En el corte hubo cinco identidades con 22 fotos para dos cupos. Se usó desempate alfabético. La guía anterior describe el filtro y el orden por frecuencia sin especificar una lista de identidades ni cómo resolver ese empate.

### Diferencia de reconocimiento entre Olivetti y LFW

Olivetti tiene 40 identidades con seis fotos de TRAIN por clase y retratos de captura relativamente controlada. LFW tiene 50 identidades con entre 14 y 317 fotos de TRAIN por clase. Su clase más frecuente concentra el 19,1 % de TRAIN y las fotos varían más en pose, iluminación, fondo y oclusiones. [Base de rostros de AT&T](https://www.cst.cam.ac.uk/research/dtg/attarchive/facedatabase.html) · [Descripción original de LFW](https://people.cs.umass.edu/~elm/papers/lfw.pdf)

Con CVAE de 64 componentes y CNN 1D, LFW obtuvo 0,487 de macro-F1 y 58,4 % de acierto, frente a 0,888 y 90,0 % en Olivetti. En LFW, la tasa media de reconocimiento por identidad fue 36,8 % para las clases con hasta 17 fotos de TRAIN y 59,3 % para las de al menos 30, promediando las tres semillas. El patrón es consistente con un efecto del desbalance. La comparación entre bases combina diferencias de captura, distribución de fotos y número de identidades. [Resultados de TEST](docs/resultados-test.csv)

### Preparación de la entrega

- Dejar los checkpoints, las particiones, el mapa de etiquetas y la normalización vinculados a cada corrida. Armar el ZIP con el código, el README, las dependencias y los artefactos que necesita la demo. Mantener fuera del ZIP las cachés, los entornos virtuales, las credenciales y los respaldos locales. Revisar el contenido del archivo y verificar la interfaz con ambas bases, ambos clasificadores y pesos guardados.
- Con los resultados cerrados, Gael redacta el informe y graba el video. En la revisión conjunta del 17, comparar las cifras del PDF y del video con las tablas y probar la demo desde el ZIP.
