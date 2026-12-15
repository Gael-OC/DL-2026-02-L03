"""Entrena una representación y busca clasificadores usando TRAIN y VAL."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import optuna
import torch
from optuna.trial import TrialState
from torch import nn

from .autoencoders import DIMENSIONS, ENCODERS
from .data import SEED, atomic_output, partition
from .training import (
    Budget,
    cpu_state,
    encode_split,
    fit_autoencoder,
    fit_classifier,
    normalize_train_val,
)

CLASSIFIERS = ("cnn1d", "fcn1d")


def load_data(base, directory):
    if base != "sintetica":
        with np.load(directory / f"{base}.npz", allow_pickle=False) as prepared:
            return {key: prepared[key] for key in ("x", "y", "classes", "train", "val")}

    generator = np.random.default_rng(SEED)
    labels = np.repeat(np.arange(4), 10)
    images = generator.uniform(0, 0.15, size=(len(labels), 64, 64)).astype(np.float32)
    for image, label in zip(images, labels):
        image[8:56, 4 + 14 * label:12 + 14 * label] += 0.65
    return partition(images, labels, [f"Sintética {label}" for label in range(4)], np.arange(len(labels)))


def train_val_data(data):
    images, labels = data["x"], data["y"]
    size = len(labels)
    if images.shape != (size, 1, 64, 64) or images.dtype != np.float32:
        raise ValueError("Se esperaban imágenes float32 [N,1,64,64].")
    if labels.shape != (size,) or labels.dtype != np.int64:
        raise ValueError("Se esperaban etiquetas int64 [N].")
    indices = (data["train"], data["val"])
    if any(split.ndim != 1 or not len(split) or split.dtype.kind not in "iu" for split in indices):
        raise ValueError("TRAIN y VAL deben ser vectores de índices enteros no vacíos.")
    selected = np.concatenate(indices)
    if selected.min() < 0 or selected.max() >= size or len(np.unique(selected)) != len(selected):
        raise ValueError("TRAIN y VAL deben usar índices válidos sin duplicados ni solapamientos.")
    expected_labels = np.arange(len(data["classes"]))
    splits = tuple((images[split], labels[split]) for split in indices)
    if any(not np.array_equal(np.unique(y), expected_labels) for _, y in splits):
        raise ValueError("TRAIN y VAL deben contener todas las clases.")
    return splits


def synthetic_classifier(_tipo, d, C, _params):
    """Clasificador de prueba con la misma entrada [B,1,d] y salida [B,C]."""
    return nn.Sequential(nn.Flatten(start_dim=1), nn.Linear(d, C))


def baseline_parameters(kind):
    params = {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 32, "width": 16}
    if kind == "cnn1d":
        params.update(kernel=3, dropout=0.2)
    return params


def suggest_parameters(trial, kind):
    params = {
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32]),
        "width": trial.suggest_categorical("width", [16, 32]),
    }
    if kind == "cnn1d":
        params.update(kernel=trial.suggest_categorical("kernel", [3, 5]),
                      dropout=trial.suggest_categorical("dropout", [0.0, 0.2, 0.4]))
    return params


def save_json(path, value):
    with atomic_output(path, "w", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


def save_weights(path, model):
    with atomic_output(path, "wb") as output:
        torch.save(cpu_state(model), output)


def search_classifier(directory, factory, kind, dimension, classes, codes, device, budget):
    directory.mkdir()
    study = optuna.create_study(
        storage=f"sqlite:///{(directory / 'study.sqlite3').resolve()}",
        study_name=kind,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=3),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=10, interval_steps=5),
    )
    study.enqueue_trial(baseline_parameters(kind), user_attrs={"baseline": True})

    def objective(trial):
        trial.set_user_attr("seed", SEED)
        params = suggest_parameters(trial, kind)
        model, result = fit_classifier(factory, kind, dimension, classes, codes, params, SEED, device, budget, trial)
        checkpoint = f"trial-{trial.number}.pt"
        save_weights(directory / checkpoint, model)
        save_json(directory / f"trial-{trial.number}.json", result)
        trial.set_user_attr("checkpoint", checkpoint)
        return result["validation"]["macro_f1"]

    try:
        study.optimize(objective, n_trials=budget.trials, catch=(FloatingPointError,))
    finally:
        export_trials(directory / "trials.csv", study.trials, seed=SEED)

    trials = study.trials
    completed = [trial for trial in trials if trial.state == TrialState.COMPLETE]
    if not completed:
        raise RuntimeError(f"El estudio {directory} terminó sin trials válidos.")
    winner = max(completed, key=lambda trial: (trial.value, -trial.number))
    best = {
        "trial": winner.number,
        "params": winner.params,
        "best_epoch": winner.user_attrs["best_epoch"],
        "val_macro_f1": winner.value,
        "checkpoint": winner.user_attrs["checkpoint"],
        "baseline_val_macro_f1": trials[0].value if trials[0].state == TrialState.COMPLETE else None,
        "counts": {state.name: sum(trial.state == state for trial in trials)
                   for state in (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL)},
    }
    save_json(directory / "best.json", best)
    return best


def export_trials(path, trials, *, seed):
    with atomic_output(path, "w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("trial", "state", "baseline", "val_macro_f1", "best_epoch", "seconds",
                         "checkpoint", "params", "seed", "best_val_macro_f1"))
        for trial in trials:
            attrs = trial.user_attrs
            writer.writerow((trial.number, trial.state.name, attrs.get("baseline", False), trial.value,
                             attrs.get("best_epoch"), attrs.get("seconds"), attrs.get("checkpoint"),
                             json.dumps(trial.params, sort_keys=True), attrs.get("seed", seed),
                             attrs.get("best_val_macro_f1")))


def execute(args, budget, device):
    if args.base == "sintetica":
        factory = synthetic_classifier
        classifiers = args.clasificadores or ("cnn1d",)
    else:
        from .clasificadores import crear_clasificador

        factory = crear_clasificador
        classifiers = args.clasificadores or CLASSIFIERS

    data = load_data(args.base, args.datos)
    train, val = train_val_data(data)
    classes = data["classes"].tolist()
    output = args.salida
    output.mkdir(parents=True)
    metadata = {"base": args.base, "encoder": args.encoder, "d": args.dimension, "seed": SEED,
                "classes": classes, "budget": asdict(budget), "torch": torch.__version__,
                "optuna": optuna.__version__, "numpy": np.__version__,
                "synthetic_classifier": args.base == "sintetica"}
    save_json(output / "configuracion.json", metadata)

    model, encoder_metrics = fit_autoencoder(args.encoder, args.dimension, train, val, SEED, device, budget)
    train_codes = encode_split(model, train, SEED, device, budget.encoder_batch)
    val_codes = encode_split(model, val, SEED, device, budget.encoder_batch)
    train_norm, val_norm, mean, std = normalize_train_val(train_codes, val_codes)
    if not np.isfinite(train_norm).all() or not np.isfinite(val_norm).all():
        raise FloatingPointError("El encoder produjo códigos normalizados no finitos.")
    save_weights(output / "encoder.pt", model)
    with atomic_output(output / "normalizacion.npz", "wb") as file:
        np.savez_compressed(file, mean=mean, std=std, train=data["train"], val=data["val"])
    codes = {"train": train_norm, "val": val_norm, "y_train": train[1], "y_val": val[1]}
    with atomic_output(output / "codigos-desarrollo.npz", "wb") as file:
        np.savez_compressed(file, **codes, idx_train=data["train"], idx_val=data["val"])
    results = {
        kind: search_classifier(output / kind, factory, kind, args.dimension, len(classes), codes, device, budget)
        for kind in dict.fromkeys(classifiers)
    }
    save_json(output / "metricas.json", {"encoder": encoder_metrics, "classifiers": results})


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Debe ser un entero positivo.")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", choices=("sintetica", "olivetti", "lfw"), required=True)
    parser.add_argument("--datos", type=Path, default=Path("data"), help="Carpeta de los NPZ preparados")
    parser.add_argument("--salida", type=Path, required=True, help="Directorio nuevo para guardar la corrida")
    parser.add_argument("--encoder", choices=ENCODERS, default="cae")
    parser.add_argument("--dimension", type=int, choices=DIMENSIONS, default=32)
    parser.add_argument("--clasificador", dest="clasificadores", choices=CLASSIFIERS, action="append")
    parser.add_argument("--epocas-encoder", type=positive_int)
    parser.add_argument("--epocas-clasificador", type=positive_int)
    parser.add_argument("--trials", type=positive_int)
    parser.add_argument("--dispositivo", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--hilos", type=positive_int, default=2)
    args = parser.parse_args()
    if args.dispositivo == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA no está disponible en este entorno.")
    torch.set_num_threads(args.hilos)
    budget = Budget(encoder_epochs=2, classifier_epochs=2, trials=2) if args.base == "sintetica" else Budget()
    budget = replace(budget, encoder_epochs=args.epocas_encoder or budget.encoder_epochs,
                     classifier_epochs=args.epocas_clasificador or budget.classifier_epochs,
                     trials=args.trials or budget.trials)
    try:
        execute(args, budget, torch.device(args.dispositivo))
    except (ValueError, FileExistsError, FileNotFoundError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Resultados en {args.salida / 'metricas.json'}")


if __name__ == "__main__":
    main()
