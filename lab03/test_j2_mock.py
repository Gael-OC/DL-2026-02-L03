# Desde la raíz: python -m streamlit run lab03/test_j2_mock.py -- --modo normal
import argparse

import numpy as np

from lab03.app import mostrar_app

def catalogo_mock():
    # Catálogo base de J2 según PLAN_LABORATORIO y guía de arranque
    return {
        "modelos": [
            {"base": "olivetti", "encoder": "cae", "d": 32, "clasificador": "cnn1d"},
            {"base": "olivetti", "encoder": "cae", "d": 64, "clasificador": "fcn1d"},
        ],
        "fotos": {"olivetti": [0, 1]},
    }


def predecir_mock(base: str, encoder: str, d: int, clasificador: str, indice: int):
    cat = catalogo_mock()
    valido = any(
        m["base"] == base
        and m["encoder"] == encoder
        and m["d"] == d
        and m["clasificador"] == clasificador
        for m in cat["modelos"]
    )
    if not valido or indice not in cat["fotos"].get(base, []):
        raise ValueError(
            f"Combinación o foto fuera del catálogo: {(base, encoder, d, clasificador, indice)}"
        )

    # Dos imágenes sintéticas float32 de 64x64 en [0, 1] con un patrón simple legible
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    if indice == 0:
        original = 0.5 + 0.35 * np.sin((xx + yy) / 8.0)
        reconstruccion = 0.5 + 0.30 * np.sin((xx + yy) / 8.0)
        real, pred = "persona_00", "persona_00"
    else:
        original = np.clip((xx / 63.0) * 0.7 + (yy / 63.0) * 0.2, 0.0, 1.0)
        reconstruccion = np.clip((xx / 63.0) * 0.65 + (yy / 63.0) * 0.25, 0.0, 1.0)
        real, pred = "persona_01", "persona_03"

    return {
        "original": original.astype(np.float32),
        "reconstruccion": reconstruccion.astype(np.float32),
        "identidad_real": real,
        "identidad_predicha": pred,
    }


def catalogo_vacio():
    return {"modelos": [], "fotos": {}}


def predecir_error(base: str, encoder: str, d: int, clasificador: str, indice: int):
    raise FileNotFoundError("Checkpoint simulado no encontrado para probar error en UI.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modo", choices=("normal", "vacio", "error"), default="normal")
    modo = parser.parse_args().modo

    if modo == "vacio":
        mostrar_app(catalogo_vacio, predecir_mock)
    elif modo == "error":
        mostrar_app(catalogo_mock, predecir_error)
    else:
        mostrar_app(catalogo_mock, predecir_mock)
