# Interfaz web y verificación de inferencia (J2 e I2)

Prepara ambas bases y extrae los artefactos del piloto siguiendo el [README](../README.md#abrir-la-demo-con-los-pesos-del-piloto). Cada combinación necesita los pesos del encoder, la normalización calculada en TRAIN y los pesos del clasificador.

## Ejecutar la aplicación

Desde la raíz del repositorio, abre la demo con Streamlit.

```sh
python -m streamlit run lab03/app.py --server.port 8501
```

Selecciona la base, el encoder, la dimensión, el clasificador y la foto. Pulsa **Ejecutar predicción** para ver la identidad real, la predicción y ambas imágenes. El mapa opcional muestra el error absoluto por píxel dividido por el máximo de la foto elegida.

Si la app corre en un servidor con un equipo puente, reemplaza los usuarios, nombres de host y puerto en este comando y abre `http://localhost:8501` en tu navegador local.

```sh
ssh -J usuario_puente@host_puente:puerto_puente -L 8501:localhost:8501 usuario@servidor
```

## Verificar la inferencia

```sh
python -m lab03.test_i2
```

La prueba compara la foto, la reconstrucción y la predicción en las dos bases. Verifica que `pred_ok`, `real_ok`, `orig_ok` y `recon_ok` sean `True`.

Con el piloto, la app y la prueba usan VAL. Para usar la evaluación final, indica la carpeta `semilla-42` en `LAB03_RESULTADOS` y selecciona TEST con `LAB03_PARTICION=test`. [Comandos de evaluación y demo final](../README.md#evaluar-las-configuraciones-ganadoras-y-generar-la-evidencia-g5-y-g6).
