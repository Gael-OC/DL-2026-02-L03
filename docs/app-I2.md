# Interfaz web y verificación de inferencia (J2 / I2)

Este documento resume cómo ejecutar la aplicación Streamlit de inferencia (`app.py` + `lab03/inferencia.py`) y cómo verificar que las predicciones reproducen los artefactos guardados del piloto `I1`.

## Requisitos previos

- Tener preparado el entorno del proyecto y generados los archivos de datos en `data/` (`olivetti.npz` y `lfw.npz`) mediante `python -m lab03.data`.
- Tener descargados y descomprimidos los artefactos del piloto (por ejemplo, en `.local/piloto-i1-2026-12-13/`), con las carpetas `<base>-<encoder>-d<d>/`, `encoder.pt`, `normalizacion.npz` y los subdirectorios de clasificadores (`cnn1d/`, `fcn1d/`) con sus `best.json` y checkpoints.

## Ejecutar la aplicación

Desde la raíz del repositorio:

```sh
python -m streamlit run lab03/app.py --server.port 8501
```

## Acceso desde equipo local a través de servidor puente (SSH)
Si trabajas en el servidor remoto detrás de un salto/puente intermedio, puedes reenviar el puerto 8501 hacia tu equipo local con:

```sh
ssh -J puente@<ip_puente>:<puerto_puente> -L 8501:localhost:8501 <usuario_server>@<ip_server>
Luego abre http://localhost:8501 en tu navegador local.
```
## Uso de la interfaz
Selecciona los parámetros en orden:
`Base → Encoder → Dimensión (d) → Clasificador → Índice de fotografía (TEST).`
Pulsa **Ejecutar predicción**.

Revisa la Identidad real, la Identidad predicha, el indicador de coincidencia y la comparación visual entre la imagen original (64×64) y la reconstrucción del autoencoder (64×64).

Si no hay modelos disponibles en el catálogo o falta algún artefacto/índice válido, la interfaz mostrará el aviso o mensaje de error correspondiente sin detenerse.

## Verificación de consistencia (Test I2)
Al ejecutar el script de verificación contra los artefactos del piloto I1:

```sh
python -m lab03.test_i2
```

### Salida de referencia:
[olivetti | cvae | d=64 | cnn1d | idx=243] real=ID 24 | pred=ID 27 | pred_ok=True | real_ok=True | orig_ok=True | recon_ok=True
[lfw | cae | d=32 | fcn1d | idx=2479] real=Tom Ridge | pred=George W Bush | pred_ok=True | real_ok=True | orig_ok=True | recon_ok=True

Que todas las comprobaciones resulten True confirma que la interfaz y lab03/inferencia.py cargan los pesos y estadísticas de normalización (TRAIN) y reproducen exactamente la salida del ejecutor con esos checkpoints. (Nota: en los pesos del piloto I1, entrenados con 1 época inicial, es esperable que la precisión y el detalle de reconstrucción sean limitados hasta completar los entrenamientos de Optuna y semillas finales).