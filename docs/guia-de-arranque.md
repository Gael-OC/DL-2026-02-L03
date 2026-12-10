# Guía de arranque · Laboratorio 03

El [plan de trabajo](../PLAN_LABORATORIO.md) fija las interfaces y los criterios de cierre. Estas pruebas permiten trabajar con entradas sintéticas antes de integrar las bases.

El [notebook del profesor](DL_Lab03_CAE_PyTorch.ipynb) acompaña la guía como material de consulta, con sus celdas y salidas originales.

## J1 · Clasificadores

Probar ambas redes con un lote de cuatro ejemplos y cinco clases. Repetir con `d=32` y `d=64`. Esta celda solo prepara las entradas.

```python
import torch

d = 32
generador = torch.Generator().manual_seed(42)
codigos = torch.randn(4, 1, d, generator=generador, dtype=torch.float32)
etiquetas = torch.tensor([0, 1, 2, 4], dtype=torch.int64)
```

Comprobar que cada red devuelva logits `[4,5]` y que se pueda ejecutar un paso de entrenamiento con entropía cruzada. Usar los parámetros de prueba de J1 indicados en el plan. El notebook docente del curso muestra la CNN 1D en la sección 15 y la carga de la FCN en la 15.5. [Referencia de FCN de tsai](https://timeseriesai.github.io/tsai/models.fcn.html)

## J2 · Interfaz web

Usar el catálogo de ejemplo de la sección 2 del plan. Para simular `predecir()`, devolver dos arrays NumPy `float32` de forma `[64,64]` con valores entre 0 y 1 y dos etiquetas ficticias. Probar que la interfaz muestre las imágenes y etiquetas al elegir una foto. Verificar también el caso de un catálogo vacío.

Las bases Olivetti y LFW se incorporan en el piloto de integración.
