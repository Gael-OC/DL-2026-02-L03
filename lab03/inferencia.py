"""Carga pesos y estadísticas del ejecutor para la demo de Streamlit."""

from __future__ import annotations

import json
import os
from operator import index
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .autoencoders import DIMENSIONS, ENCODERS, create_autoencoder
from .clasificadores import crear_clasificador
from .data import SEED
from .ejecutor import CLASSIFIERS
from .training import classifier_logits

ROOT = Path(__file__).resolve().parents[1]
BASES = ("olivetti", "lfw")
ModelKey = tuple[str, str, int, str]


def _photo_partition() -> str:
    partition = os.environ.get("LAB03_PARTICION", "val")
    if partition not in ("val", "test"):
        raise ValueError("LAB03_PARTICION debe ser val o test.")
    return partition


def _model_runs() -> dict[ModelKey, Path]:
    root = Path(os.environ.get("LAB03_RESULTADOS", ROOT / ".local" / "piloto-i1-2026-12-13"))
    runs: dict[ModelKey, Path] = {}
    for path in sorted(root.rglob("configuracion.json")):
        cfg = json.loads(path.read_text(encoding="utf-8"))
        base, encoder, dimension = cfg.get("base"), cfg.get("encoder"), cfg.get("d")
        if base not in BASES or encoder not in ENCODERS or dimension not in DIMENSIONS or cfg.get("seed") != SEED:
            continue
        for classifier in CLASSIFIERS:
            if (path.parent / classifier / "best.json").is_file():
                runs.setdefault((base, encoder, dimension, classifier), path.parent)
    return runs


def catalogo() -> dict[str, Any]:
    partition = _photo_partition()
    models = [
        {"base": base, "encoder": encoder, "d": dimension, "clasificador": classifier}
        for base, encoder, dimension, classifier in _model_runs()
    ]
    photos = {}
    for base in {model["base"] for model in models}:
        path = ROOT / "data" / f"{base}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as data:
                photos[base] = sorted(data[partition].tolist())
    return {"modelos": models, "fotos": photos}


@torch.inference_mode()
def predecir(base: str, encoder: str, d: int, clasificador: str, indice: int) -> dict[str, Any]:
    key = (base, encoder, d, clasificador)
    run = _model_runs().get(key)
    if run is None:
        raise ValueError(f"Combinación fuera del catálogo: {key}.")

    partition = _photo_partition()
    try:
        photo = index(indice)
    except TypeError as error:
        raise ValueError("El índice de la fotografía debe ser un entero.") from error

    with np.load(ROOT / "data" / f"{base}.npz", allow_pickle=False) as data:
        if photo not in data[partition]:
            raise ValueError(f"La foto {photo} no pertenece a {partition.upper()} de {base}.")
        image = data["x"][photo]
        real_label = int(data["y"][photo])
        classes = data["classes"].tolist()
        train, val = data["train"], data["val"]

    config = json.loads((run / "configuracion.json").read_text(encoding="utf-8"))
    if classes != config["classes"]:
        raise ValueError(f"Las clases de {base} difieren de las de la corrida {run.name}.")
    with np.load(run / "normalizacion.npz", allow_pickle=False) as stats:
        if not np.array_equal(train, stats["train"]) or not np.array_equal(val, stats["val"]):
            raise ValueError(f"Las particiones de {base} difieren de las de la corrida {run.name}.")
        mean = stats["mean"]
        std = np.maximum(stats["std"], 1e-6)

    classifier_dir = run / clasificador
    best = json.loads((classifier_dir / "best.json").read_text(encoding="utf-8"))
    autoencoder = create_autoencoder(encoder, d).eval()
    autoencoder.load_state_dict(torch.load(run / "encoder.pt", map_location="cpu", weights_only=True))
    model = crear_clasificador(clasificador, d, len(classes), best["params"]).eval()
    model.load_state_dict(torch.load(classifier_dir / best["checkpoint"], map_location="cpu", weights_only=True))

    latent = autoencoder.encode(torch.from_numpy(image).unsqueeze(0))
    reconstruction = autoencoder.decoder(latent)[0, 0].numpy()
    normalized = torch.from_numpy((latent.numpy() - mean) / std)
    scores = classifier_logits(model, normalized, len(classes))
    predicted_label = scores.argmax(1).item()
    return {
        "original": image[0],
        "reconstruccion": reconstruction,
        "identidad_real": classes[real_label],
        "identidad_predicha": classes[predicted_label],
    }
