# lab03/app.py
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Callable
import numpy as np
import streamlit as st

CatalogoFn = Callable[[], dict[str, Any]]
PredecirFn = Callable[[str, str, int, str, int], dict[str, Any]]

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

def _validar_imagen_64x64(arr: Any, nombre: str) -> np.ndarray:
    img = np.asarray(arr, dtype=np.float32)
    if img.shape != (64, 64):
        raise ValueError(f"'{nombre}' debe tener forma (64, 64), recibido {img.shape}.")
    return np.clip(img, 0.0, 1.0)


def mostrar_app(catalogo: CatalogoFn, predecir: PredecirFn) -> None:
    st.set_page_config(
        page_title="Lab 03 · Reconocimiento de rostros en espacio latente",
        layout="wide",
    )
    st.title("Reconocimiento de identidades y reconstrucción facial")
    st.caption("Explorador interactivo de autoencoders y clasificadores 1D (Lab 03)")

    try:
        datos_catalogo = catalogo() or {}
    except Exception as exc:
        st.error(f"No se pudo cargar el catálogo de modelos: {exc}")
        return

    modelos: list[dict[str, Any]] = list(datos_catalogo.get("modelos") or [])
    fotos_por_base: dict[str, list[int]] = dict(datos_catalogo.get("fotos") or {})

    if not modelos:
        st.warning(
            "No hay combinaciones de modelos disponibles en el catálogo (`modelos` está vacío). "
            "Verifica los artefactos o la configuración del catálogo antes de ejecutar inferencia."
        )
        return

    # 1. Selector de base
    bases = list(dict.fromkeys(m["base"] for m in modelos if "base" in m))
    if not bases:
        st.warning("El catálogo no contiene bases válidas.")
        return

    col_sel1, col_sel2, col_sel3 = st.columns(3)
    with col_sel1:
        base_sel = st.selectbox("1. Base de datos", options=bases)

    modelos_base = [m for m in modelos if m.get("base") == base_sel]

    # 2. Selector de encoder (filtrado por base)
    encoders = list(dict.fromkeys(m["encoder"] for m in modelos_base if "encoder" in m))
    with col_sel2:
        encoder_sel = st.selectbox("2. Encoder", options=encoders)

    modelos_enc = [m for m in modelos_base if m.get("encoder") == encoder_sel]

    # 3. Selector de dimensión (filtrado por base + encoder)
    dimensiones = sorted(
        list(dict.fromkeys(int(m["d"]) for m in modelos_enc if "d" in m))
    )
    with col_sel3:
        dim_sel = st.selectbox("3. Dimensión latente (d)", options=dimensiones)

    modelos_dim = [m for m in modelos_enc if int(m.get("d", -1)) == int(dim_sel)]

    # 4. Selector de clasificador (filtrado por base + encoder + dimensión)
    clasificadores = list(
        dict.fromkeys(m["clasificador"] for m in modelos_dim if "clasificador" in m)
    )

    # 5. Selector de foto (filtrado por base)
    fotos_base = [int(idx) for idx in fotos_por_base.get(base_sel, [])]

    col_sel4, col_sel5 = st.columns(2)
    with col_sel4:
        clf_sel = st.selectbox("4. Clasificador", options=clasificadores)
    with col_sel5:
        if fotos_base:
            foto_sel = st.selectbox("5. Índice de fotografía", options=fotos_base)
        else:
            foto_sel = None

    if not fotos_base or foto_sel is None:
        st.info(f"No hay índices de fotografías disponibles para la base '{base_sel}'.")
        return

    
    firma_actual = (base_sel, encoder_sel, int(dim_sel), clf_sel, int(foto_sel))
    if st.session_state.get("ultima_firma") != firma_actual:
        st.session_state.pop("ultimo_resultado", None)
        st.session_state["ultima_firma"] = firma_actual

    st.caption(
        f"Selección actual → Base: **{base_sel}** | Encoder: **{encoder_sel}** | "
        f"Dimensión: **{int(dim_sel)}** | Clasificador: **{clf_sel}** | Foto (TEST): **{int(foto_sel)}**"
    )

    if st.button("Ejecutar predicción", type="primary"):
        try:
            resultado = predecir(
                base_sel,
                encoder_sel,
                int(dim_sel),
                clf_sel,
                int(foto_sel),
            )
            original = _validar_imagen_64x64(resultado["original"], "original")
            reconstruccion = _validar_imagen_64x64(resultado["reconstruccion"], "reconstruccion")
            identidad_real = str(resultado["identidad_real"])
            identidad_predicha = str(resultado["identidad_predicha"])
            st.session_state["ultimo_resultado"] = {
                "original": original,
                "reconstruccion": reconstruccion,
                "identidad_real": identidad_real,
                "identidad_predicha": identidad_predicha,
            }
        except (ValueError, FileNotFoundError) as exc:
            st.session_state.pop("ultimo_resultado", None)
            st.error(f"Error de validación o artefactos: {exc}")
            return
        except KeyError as exc:
            st.session_state.pop("ultimo_resultado", None)
            st.error(f"La respuesta de `predecir` omitió una clave requerida: {exc}")
            return
        except Exception as exc:
            st.session_state.pop("ultimo_resultado", None)
            st.error(f"Error inesperado durante la inferencia: {exc}")
            return

    guardado = st.session_state.get("ultimo_resultado")
    if guardado is None:
        st.info("Selecciona los parámetros en orden y presiona **Ejecutar predicción**.")
        return

    original = guardado["original"]
    reconstruccion = guardado["reconstruccion"]
    identidad_real = guardado["identidad_real"]
    identidad_predicha = guardado["identidad_predicha"]

    coincide = identidad_real == identidad_predicha
    st.markdown("### Resultado de inferencia")
    m1, m2, m3 = st.columns(3)
    m1.metric("Identidad real", identidad_real)
    m2.metric("Identidad predicha", identidad_predicha)
    m3.metric("Coincidencia", "Acierto" if coincide else "Error")

    mostrar_diff = st.checkbox("Mostrar mapa de error absoluto de reconstrucción", value=False)

    if mostrar_diff:
        error_abs = np.abs(original - reconstruccion)
        error_abs = (error_abs / max(float(error_abs.max()), 1e-6)).astype(np.float32)
        c1, c2, c3 = st.columns(3)
        c1.markdown("**Original (64×64)**")
        c1.image(original, clamp=True, width="stretch")
        c2.markdown("**Reconstrucción (64×64)**")
        c2.image(reconstruccion, clamp=True, width="stretch")
        c3.markdown("**Error normalizado |X - X̂|**")
        c3.image(error_abs, clamp=True, width="stretch")
    else:
        c1, c2 = st.columns(2)
        c1.markdown("**Original (64×64)**")
        c1.image(original, clamp=True, width="stretch")
        c2.markdown("**Reconstrucción (64×64)**")
        c2.image(reconstruccion, clamp=True, width="stretch")


def _cargar_funciones_reales() -> tuple[CatalogoFn, PredecirFn]:
    from lab03.inferencia import catalogo, predecir  # type: ignore

    return catalogo, predecir


if __name__ == "__main__":
    try:
        cat_fn, pred_fn = _cargar_funciones_reales()
        mostrar_app(cat_fn, pred_fn)
    except Exception as exc:
        st.set_page_config(page_title="Lab 03 · Error de carga", layout="wide")
        st.error(f"No se pudo inicializar `inferencia`: {exc}")