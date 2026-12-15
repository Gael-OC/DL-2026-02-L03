# test_i2.py
import json
from pathlib import Path
import sys

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent.parent
RUNS_DIR = RAIZ / ".local/piloto-i1-2026-12-13"
DATA_DIR = RAIZ / "data"
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from lab03.autoencoders import create_autoencoder
from lab03.clasificadores import crear_clasificador
from lab03.inferencia import predecir


def verificar_caso(base: str, encoder: str, d: int, clasificador: str, indice: int) -> None:
    run_dir = RUNS_DIR / f"{base}-{encoder}-d{d}"
    best_info = json.loads((run_dir / clasificador / "best.json").read_text(encoding="utf-8"))
    ckpt_path = run_dir / clasificador / best_info["checkpoint"]

    with np.load(DATA_DIR / f"{base}.npz", allow_pickle=False) as ds:
        x_img = ds["x"][indice].astype(np.float32)  # [1, 64, 64]
        y_real = int(ds["y"][indice])
        classes = [str(c) for c in ds["classes"].tolist()]

    with np.load(run_dir / "normalizacion.npz", allow_pickle=False) as norm:
        mean = norm["mean"].astype(np.float32)
        std = np.maximum(norm["std"].astype(np.float32), 1e-6)

    ae = create_autoencoder(encoder, d)
    ae.load_state_dict(torch.load(run_dir / "encoder.pt", map_location="cpu", weights_only=True))
    ae.eval()

    clf = crear_clasificador(clasificador, d=d, C=len(classes), params=best_info.get("params", {}))
    clf.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    clf.eval()

    with torch.inference_mode():
        x_batch = torch.from_numpy(x_img).unsqueeze(0)  # [1, 1, 64, 64]
        recon_ref = np.clip(ae(x_batch)[0, 0].numpy(), 0.0, 1.0).astype(np.float32)
        z = ae.encode(x_batch).numpy().astype(np.float32)
        z_norm = ((z - mean) / std).astype(np.float32)
        logits = clf(torch.from_numpy(z_norm).unsqueeze(1))  # [1, 1, d] -> [1, C]
        pred_idx_ref = int(logits.argmax(dim=1).item())

    out = predecir(base, encoder, d, clasificador, indice)

    coincide_pred = out["identidad_predicha"] == classes[pred_idx_ref]
    coincide_real = out["identidad_real"] == classes[y_real]
    coincide_orig = np.allclose(out["original"], np.clip(x_img[0], 0.0, 1.0), atol=1e-6)
    coincide_recon = np.allclose(out["reconstruccion"], recon_ref, atol=1e-6)

    print(
        f"[{base} | {encoder} | d={d} | {clasificador} | idx={indice}] "
        f"real={out['identidad_real']} | pred={out['identidad_predicha']} | "
        f"pred_ok={coincide_pred} | real_ok={coincide_real} | "
        f"orig_ok={coincide_orig} | recon_ok={coincide_recon}"
    )
    assert coincide_pred and coincide_real and coincide_orig and coincide_recon


if __name__ == "__main__":
    # Toma un par de índices de TEST de cada base para contrastar con lo que ves en Streamlit
    with np.load(DATA_DIR / "olivetti.npz", allow_pickle=False) as o_ds:
        idx_o = int(o_ds["test"][0])
    with np.load(DATA_DIR / "lfw.npz", allow_pickle=False) as l_ds:
        idx_l = int(l_ds["test"][0])

    verificar_caso("olivetti", "cvae", 64, "cnn1d", idx_o)
    verificar_caso("lfw", "cae", 32, "fcn1d", idx_l)