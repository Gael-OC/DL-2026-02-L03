# Demo de Streamlit

Prepara las bases y extrae el piloto según el [README](../README.md#abrir-la-demo-con-los-pesos-del-piloto).

Desde la raíz del repositorio, abre la aplicación y ejecuta la prueba de paridad en otra terminal.

```sh
python -m streamlit run lab03/app.py --server.port 8501
python -m lab03.test_i2
```

La prueba compara la foto, la reconstrucción y la predicción en las dos bases. Con el piloto usa VAL. Para la demo final, `LAB03_RESULTADOS` apunta a la carpeta `semilla-42` de la evaluación y `LAB03_PARTICION=test` selecciona las fotos de TEST.
