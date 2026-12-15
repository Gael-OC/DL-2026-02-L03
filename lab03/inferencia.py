# lab03/inferencia.py
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent.parent
RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from lab03.autoencoders import DIMENSIONS, ENCODERS, create_autoencoder
from lab03.clasificadores import crear_clasificador

BASES = ("olivetti", "lfw")
CLASSIFIERS = ("cnn1d", "fcn1d")

def _data_dir() -> Path:
    return RAIZ / "data"


def _runs_dir() -> Path:
    # Ajusta aquí la ruta donde descomprimiste piloto-i1-2026-12-13.tar.gz (o las corridas de semilla 42)
    return RAIZ / ".local/piloto-i1-2026-12-13"


def _load_dataset(base: str) -> dict[str, np.ndarray]:
    npz_path = _data_dir() / f"{base}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de datos '{npz_path}'.")
    with np.load(npz_path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _find_run_dir(base: str, encoder: str, d: int, clasificador: str) -> Path | None:
    runs_root = _runs_dir()
    if not runs_root.exists():
        return None
    for cfg_path in sorted(runs_root.rglob("configuracion.json")):
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if (
            cfg.get("base") == base
            and cfg.get("encoder") == encoder
            and int(cfg.get("d", -1)) == int(d)
            and (cfg_path.parent / clasificador / "best.json").exists()
        ):
            return cfg_path.parent
    return None


def catalogo() -> dict[str, Any]:
    modelos: list[dict[str, Any]] = []
    fotos: dict[str, list[int]] = {}

    for base in BASES:
        npz_path = _data_dir() / f"{base}.npz"
        if npz_path.exists():
            with np.load(npz_path, allow_pickle=False) as archive:
                if "test" in archive.files:
                    fotos[base] = [int(i) for i in np.sort(archive["test"]).tolist()]

    runs_root = _runs_dir()
    if runs_root.exists():
        for cfg_path in sorted(runs_root.rglob("configuracion.json")):
            run_dir = cfg_path.parent
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            base = cfg.get("base")
            encoder = cfg.get("encoder")
            try:
                d = int(cfg.get("d"))
            except (TypeError, ValueError):
                continue
            if base not in BASES or encoder not in ENCODERS or d not in DIMENSIONS:
                continue
            for clf in CLASSIFIERS:
                if (run_dir / clf / "best.json").exists():
                    modelos.append({
                        "base": base,
                        "encoder": encoder,
                        "d": d,
                        "clasificador": clf,
                    })

    return {"modelos": modelos, "fotos": fotos}


def predecir(base: str, encoder: str, d: int, clasificador: str, indice: int) -> dict[str, Any]:
    cat = catalogo()
    idx_int = int(indice)
    d_int = int(d)

    valido = any(
        m["base"] == base
        and m["encoder"] == encoder
        and int(m["d"]) == d_int
        and m["clasificador"] == clasificador
        for m in cat["modelos"]
    )
    fotos_disponibles = cat["fotos"].get(base, [])
    if not valido or idx_int not in fotos_disponibles:
        raise ValueError(
            f"Combinación o foto fuera del catálogo: base={base!r}, encoder={encoder!r}, "
            f"d={d_int!r}, clasificador={clasificador!r}, indice={idx_int!r}."
        )

    dataset = _load_dataset(base)
    x_all = dataset["x"]
    y_all = dataset["y"]
    if idx_int < 0 or idx_int >= len(y_all):
        raise ValueError(f"Índice {idx_int} fuera de rango para la base '{base}'.")

    run_dir = _find_run_dir(base, encoder, d_int, clasificador)
    if run_dir is None:
        raise FileNotFoundError(
            f"No se encontró carpeta de corrida para {(base, encoder, d_int, clasificador)}."
        )

    best_path = run_dir / clasificador / "best.json"
    enc_path = run_dir / "encoder.pt"
    norm_path = run_dir / "normalizacion.npz"
    for path in (best_path, enc_path, norm_path):
        if not path.exists():
            raise FileNotFoundError(f"Falta artefacto requerido: '{path}'.")

    best_info = json.loads(best_path.read_text(encoding="utf-8"))
    clf_path = run_dir / clasificador / best_info["checkpoint"]
    if not clf_path.exists():
        raise FileNotFoundError(f"Falta checkpoint del clasificador: '{clf_path}'.")

    with np.load(norm_path, allow_pickle=False) as norm:
        mean = np.asarray(norm["mean"], dtype=np.float32)
        std = np.maximum(np.asarray(norm["std"], dtype=np.float32), 1e-6)

    classes = [str(name) for name in dataset["classes"].tolist()]
    x_img = np.asarray(x_all[idx_int], dtype=np.float32)  # [1, 64, 64]
    y_real_idx = int(y_all[idx_int])

    device = torch.device("cpu")
    ae_model = create_autoencoder(encoder, d_int).to(device)
    ae_model.load_state_dict(torch.load(enc_path, map_location=device, weights_only=True))
    ae_model.eval()

    clf_model = crear_clasificador(
        clasificador,
        d=d_int,
        C=len(classes),
        params=best_info.get("params", {}),
    ).to(device)
    clf_model.load_state_dict(torch.load(clf_path, map_location=device, weights_only=True))
    clf_model.eval()

    x_batch = torch.from_numpy(x_img).unsqueeze(0).to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        recon_batch = ae_model(x_batch)
        z_code = ae_model.encode(x_batch).cpu().numpy().astype(np.float32)
        z_norm = ((z_code - mean) / std).astype(np.float32)
        logits = clf_model(torch.from_numpy(z_norm).unsqueeze(1).to(device=device))
        y_pred_idx = int(logits.argmax(dim=1).item())

    original = np.clip(x_img[0], 0.0, 1.0).astype(np.float32)
    reconstruccion = np.clip(recon_batch[0, 0].cpu().numpy(), 0.0, 1.0).astype(np.float32)

    return {
        "original": original,
        "reconstruccion": reconstruccion,
        "identidad_real": classes[y_real_idx],
        "identidad_predicha": classes[y_pred_idx],
    }