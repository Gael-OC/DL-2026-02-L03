"""Reentrena la selección de Optuna y evalúa los mejores pesos de VAL en TEST."""

import argparse
import hashlib
import json
import multiprocessing
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from fcntl import LOCK_EX, LOCK_NB, flock
from importlib.metadata import version
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from .autoencoders import DIMENSIONS, ENCODERS
from .clasificadores import crear_clasificador
from .data import SEED, atomic_output
from .ejecutor import CLASSIFIERS, load_data, positive_int, save_json, save_weights, train_val_data
from .training import (
    Budget,
    classifier_predictions,
    encode_split,
    fit_autoencoder,
    fit_classifier,
    make_loader,
    metrics,
    normalize_train_val,
)

BASES = ("olivetti", "lfw")
SEEDS = (42, 123, 2026)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _freeze_selection(path, output, data_dir, device, threads):
    source = path.read_bytes()
    winners = json.loads(source)
    keys = [(row["base"], row["encoder"], row["d"], row["clasificador"]) for row in winners]
    expected = set(product(BASES, ENCODERS, DIMENSIONS, CLASSIFIERS))
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Se requiere un ganador de Optuna por cada uno de los 24 estudios.")
    for row in winners:
        if row["seed_g4"] != SEED or row["encoder_budget"] != asdict(Budget()):
            raise ValueError("La selección no corresponde al protocolo de búsqueda del laboratorio.")
        if sum(row["counts"].values()) != Budget().trials or not row["counts"]["COMPLETE"]:
            raise ValueError("La selección contiene un estudio sin resultados completos.")
    snapshot = {
        "seleccion_sha256": hashlib.sha256(source).hexdigest(),
        "ganadores": winners,
        "bases_sha256": {base: _sha256(data_dir / f"{base}.npz") for base in BASES},
        "semillas": list(SEEDS),
        "dispositivo": device,
        "hilos_por_proceso": threads,
        "entorno": {
            "sistema": platform.platform(),
            "python": platform.python_version(),
            **{name: version(name) for name in ("torch", "tsai", "numpy", "scikit-learn")},
        },
    }
    frozen = output / "seleccion.json"
    if frozen.is_file():
        if json.loads(frozen.read_text(encoding="utf-8")) != snapshot:
            raise ValueError("La selección, los datos o el entorno cambiaron. Usa otra carpeta de salida.")
    else:
        save_json(frozen, snapshot)
    return winners, snapshot["seleccion_sha256"]


def _save_arrays(path, **arrays):
    with atomic_output(path, "wb") as output:
        np.savez_compressed(output, **arrays)


@torch.inference_mode()
def _evaluate_encoder(model, split, seed, device, batch_size, mean, std):
    codes, previews = [], None
    squared_error = 0.0
    started = perf_counter()
    for images, _ in make_loader(*split, batch_size, seed):
        images = images.to(device)
        latent = model.encode(images)
        reconstruction = model.decoder(latent)
        squared_error += (reconstruction - images).square().sum().item()
        codes.append(latent.cpu().numpy())
        if previews is None:
            previews = reconstruction[:6, 0].cpu().numpy()
    test_mse = squared_error / split[0].size
    test_codes = (np.concatenate(codes) - mean) / std
    if not np.isfinite(test_codes).all() or not np.isfinite(test_mse):
        raise FloatingPointError("La reconstrucción o los códigos de TEST contienen valores no finitos.")
    return test_mse, test_codes, previews, perf_counter() - started


def _evaluate_run(destination, data_dir, case, seed, winners, selection_hash, device_name, threads):
    torch.set_num_threads(threads)
    base, encoder, dimension = case
    device = torch.device(device_name)
    budget = Budget(**winners["cnn1d"]["encoder_budget"])
    data = load_data(base, data_dir)
    train, val = train_val_data(data)
    classes = data["classes"].tolist()
    target = destination / f"semilla-{seed}" / f"{base}-{encoder}-d{dimension}"
    if (target / "metricas.json").is_file():
        files = ["configuracion.json", "encoder.pt", "normalizacion.npz", "codigos-train.npz", "reconstrucciones.npz"]
        files.extend(f"{kind}/{file}" for kind in CLASSIFIERS for file in ("best.json", "modelo.pt", "predicciones.npz"))
        if not all((target / file).is_file() for file in files):
            raise FileNotFoundError(f"Faltan artefactos en {target}.")
        recorded = json.loads((target / "configuracion.json").read_text(encoding="utf-8"))
        if (recorded["base"], recorded["encoder"], recorded["d"], recorded["seed"],
                recorded["seleccion_sha256"]) != (*case, seed, selection_hash):
            raise ValueError(f"La corrida guardada no corresponde a la selección en {target}.")
        return target, True

    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Inicio {target.parent.name}/{target.name}", flush=True)
    started = perf_counter()
    model, encoder_result = fit_autoencoder(encoder, dimension, train, val, seed, device, budget)
    train_z = encode_split(model, train, seed, device, budget.encoder_batch)
    val_z = encode_split(model, val, seed, device, budget.encoder_batch)
    train_z, val_z, mean, std = normalize_train_val(train_z, val_z)
    if not np.isfinite(train_z).all() or not np.isfinite(val_z).all():
        raise FloatingPointError("El encoder produjo códigos no finitos.")
    codes = {"train": train_z, "val": val_z, "y_train": train[1], "y_val": val[1]}

    classifiers = {
        kind: fit_classifier(crear_clasificador, kind, dimension, len(classes),
                             codes, winners[kind]["params"], seed, device, budget)
        for kind in CLASSIFIERS
    }

    with np.load(data_dir / f"{base}.npz", allow_pickle=False) as archive:
        indices = archive["test"]
    if not np.array_equal(np.sort(np.concatenate((data["train"], data["val"], indices))),
                          np.arange(len(data["y"]))):
        raise ValueError(f"Las particiones de {base} no cubren la base sin solapamientos.")
    test = data["x"][indices], data["y"][indices]
    mse, test_z, previews, encoder_test_seconds = _evaluate_encoder(
        model, test, seed, device, budget.encoder_batch, mean, std,
    )

    with TemporaryDirectory(prefix=".parcial-", dir=target.parent) as temporary:
        stage = Path(temporary) / target.name
        stage.mkdir()
        save_json(stage / "configuracion.json", {
            "base": base, "encoder": encoder, "d": dimension, "seed": seed,
            "classes": classes, "budget": asdict(budget), "seleccion_sha256": selection_hash,
        })
        save_weights(stage / "encoder.pt", model)
        _save_arrays(stage / "normalizacion.npz", mean=mean, std=std, train=data["train"], val=data["val"])
        _save_arrays(stage / "codigos-train.npz", z=train_z, y=train[1], indices=data["train"])
        _save_arrays(stage / "reconstrucciones.npz", indices=indices[:len(previews)],
                     originales=test[0][:len(previews), 0], reconstrucciones=previews)
        results = {}
        for kind, (classifier, result) in classifiers.items():
            directory = stage / kind
            directory.mkdir()
            params = winners[kind]["params"]
            loader = make_loader(test_z, test[1], params["batch_size"], seed)
            test_started = perf_counter()
            real, predicted = classifier_predictions(classifier, loader, len(classes), device)
            result["test_seconds"] = perf_counter() - test_started
            result["test"] = metrics(real, predicted, len(classes))
            result["trial_g4"] = winners[kind]["trial"]
            results[kind] = result
            save_weights(directory / "modelo.pt", classifier)
            save_json(directory / "best.json", {
                "params": params, "checkpoint": "modelo.pt", "best_epoch": result["best_epoch"],
                "trial_g4": result["trial_g4"], "val_macro_f1": result["validation"]["macro_f1"],
            })
            _save_arrays(directory / "predicciones.npz", indices=indices, real=real, predicted=predicted)
        save_json(stage / "metricas.json", {
            "encoder": {**encoder_result, "test_mse": mse, "test_seconds": encoder_test_seconds},
            "classifiers": results, "seconds": perf_counter() - started,
        })
        stage.rename(target)
    return target, False


def _run(args):
    winners, selection_hash = _freeze_selection(
        args.seleccion, args.salida, args.datos, args.dispositivo, args.hilos,
    )
    by_key = {(w["base"], w["encoder"], w["d"], w["clasificador"]): w for w in winners}
    cases = tuple(product(reversed(BASES), ENCODERS, DIMENSIONS))
    started = perf_counter()
    init = datetime.now(timezone.utc).isoformat()
    with ProcessPoolExecutor(
        max_workers=args.procesos, mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        pending = []
        for base, encoder, dimension in cases:
            case = (base, encoder, dimension)
            selected = {kind: by_key[(*case, kind)] for kind in CLASSIFIERS}
            for seed in SEEDS:
                pending.append(executor.submit(
                    _evaluate_run, args.salida, args.datos, case, seed,
                    selected, selection_hash, args.dispositivo, args.hilos,
                ))
        reused = 0
        for count, task in enumerate(as_completed(pending), 1):
            path, exists = task.result()
            reused += exists
            print(f"[{count}/{len(pending)}] {path.relative_to(args.salida)}", flush=True)
    execution = args.salida / "ejecucion.json"
    if reused != len(pending) or not execution.is_file():
        save_json(execution, {
            "inicio": init, "segundos": perf_counter() - started,
            "procesos": args.procesos, "representaciones_por_semilla": len(cases),
            "conjuntos_de_pesos": len(pending), "evaluaciones_test": len(pending) * len(CLASSIFIERS),
            "conjuntos_reutilizados": reused,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seleccion", type=Path, required=True, help="JSON de los 24 ganadores de G4")
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--datos", type=Path, default=Path("data"))
    parser.add_argument("--dispositivo", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--hilos", type=positive_int, default=2)
    parser.add_argument("--procesos", type=positive_int, default=1)
    args = parser.parse_args()
    if args.dispositivo == "cuda" and (not torch.cuda.is_available() or args.procesos > 1):
        parser.error("CUDA requiere una GPU disponible y un solo proceso.")
    args.salida.mkdir(parents=True, exist_ok=True)
    with (args.salida / ".evaluacion.lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            parser.error("Ya hay una evaluación activa en esa carpeta.")
        _run(args)


if __name__ == "__main__":
    main()
