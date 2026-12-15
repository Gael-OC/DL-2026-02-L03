"""Verifica las evaluaciones finales y exporta tablas y figuras del laboratorio."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .autoencoders import DIMENSIONS, ENCODERS
from .data import atomic_output
from .ejecutor import CLASSIFIERS, save_json
from .evaluacion import BASES, SEEDS, _sha256
from .training import metrics

BASE_NAMES = {"olivetti": "Olivetti", "lfw": "LFW"}
CLASSIFIER_NAMES = {"cnn1d": "CNN 1D", "fcn1d": "FCN-1D"}
COLORS = {"cnn1d": "#125a79", "fcn1d": "#b45626"}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path, rows):
    with atomic_output(path, "w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_figure(figure, path):
    with atomic_output(path, "wb") as output:
        figure.savefig(output, dpi=160, bbox_inches="tight", facecolor="white", format="png")
    plt.close(figure)


def _stats(name, values):
    return {f"{name}_media": float(np.mean(values)), f"{name}_de": float(np.std(values, ddof=1))}


def _plots(output, sample_run, case, runs):
    base, encoder, dimension = case
    title = f"{BASE_NAMES[base]} · {encoder.upper()} · d={dimension}"
    output.mkdir(parents=True, exist_ok=True)
    paths = {name: output / f"{name}.png" for name in ("reconstrucciones", "curvas", "pca-train", "confusiones")}

    with np.load(sample_run / "reconstrucciones.npz", allow_pickle=False) as samples:
        originals, reconstructions = samples["originales"], samples["reconstrucciones"]
        indices = samples["indices"]
    fig, axes = plt.subplots(2, len(indices), figsize=(10, 3.6), squeeze=False)
    for col, (photo_index, original, reconstructed) in enumerate(zip(indices, originals, reconstructions)):
        axes[0, col].set_title(f"Foto {photo_index}", fontsize=9)
        for ax, image in zip(axes[:, col], (original, reconstructed)):
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("Original")
    axes[1, 0].set_ylabel("Reconstrucción")
    fig.suptitle(f"Reconstrucción en TEST · {title} · semilla 42")
    fig.tight_layout()
    _write_figure(fig, paths["reconstrucciones"])

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    history = runs[SEEDS[0]]["encoder"]["history"]
    epochs = [row["epoch"] for row in history]
    for key, name, color in (("train_mse", "TRAIN", "#395e43"), ("val_mse", "VAL", "#77569b")):
        axes[0].plot(epochs, [row[key] for row in history], label=name, color=color)
    axes[0].set_ylabel("MSE por píxel")
    axes[0].legend(frameon=False)
    for kind in CLASSIFIERS:
        classifier = runs[SEEDS[0]]["classifiers"][kind]
        history = classifier["history"]
        epochs = [row["epoch"] for row in history]
        for ax, key in zip(axes[1:], ("train_loss", "val_macro_f1")):
            ax.plot(epochs, [row[key] for row in history], label=CLASSIFIER_NAMES[kind], color=COLORS[kind])
        axes[2].axvline(classifier["best_epoch"], linewidth=0.9, linestyle=":", color=COLORS[kind])
    axes[1].set_ylabel("Entropía cruzada · TRAIN")
    axes[2].set_ylabel("Macro-F1 · VAL")
    axes[2].set_ylim(0, 1)
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.set_xlabel("Época")
        ax.grid(axis="y", alpha=0.18)
    fig.suptitle(f"Curvas de entrenamiento · {title} · semilla 42")
    fig.tight_layout()
    _write_figure(fig, paths["curvas"])

    with np.load(sample_run / "codigos-train.npz", allow_pickle=False) as train:
        codes = train["z"].astype(np.float64)
        labels = train["y"]
    codes -= codes.mean(axis=0)
    _, singular, vectors = np.linalg.svd(codes, full_matrices=False)
    xy = codes @ vectors[:2].T
    explained = singular[:2] ** 2 / np.sum(singular ** 2)
    fig, ax = plt.subplots(figsize=(6.7, 4.6), layout="constrained")
    points = ax.scatter(xy[:, 0], xy[:, 1], c=labels, cmap="turbo", s=11, alpha=0.7, linewidths=0)
    ax.set(title=f"PCA exploratorio de TRAIN · {title}",
           xlabel=f"PC1 ({explained[0]:.1%})", ylabel=f"PC2 ({explained[1]:.1%})")
    fig.colorbar(points, ax=ax, label="Índice de identidad")
    _write_figure(fig, paths["pca-train"])

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.8), layout="constrained", sharey=True)
    for ax, kind in zip(axes, CLASSIFIERS):
        count = np.sum([r["classifiers"][kind]["test"]["confusion"] for r in runs.values()], axis=0)
        matrix = count / count.sum(axis=1, keepdims=True)
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        ticks = np.arange(0, count.shape[0], 5)
        ax.set(title=CLASSIFIER_NAMES[kind], xlabel="Identidad predicha", xticks=ticks, yticks=ticks)
    axes[0].set_ylabel("Identidad real")
    fig.colorbar(image, ax=axes, label="Proporción por identidad real")
    fig.suptitle(f"Confusión en TEST · {title} · tres semillas")
    _write_figure(fig, paths["confusiones"])
    return paths


def _comparison(path, base, rows):
    cases = list(product(ENCODERS, DIMENSIONS))
    lookup = {(row["encoder"], row["dimension"], row["clasificador"]): row for row in rows if row["base"] == base}
    x = np.arange(len(cases))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    for ax, metric, title in zip(axes, ("macro_f1", "accuracy"), ("Macro-F1", "Accuracy")):
        for kind, offset in zip(CLASSIFIERS, (-0.18, 0.18)):
            values = [lookup[(*case, kind)] for case in cases]
            ax.bar(x + offset, [row[f"{metric}_media"] for row in values], color=COLORS[kind],
                   yerr=[row[f"{metric}_de"] for row in values], width=0.34, capsize=3,
                   zorder=2, label=CLASSIFIER_NAMES[kind])
        ax.set(title=title, xticks=x, xticklabels=[f"{kind.upper()}\n{d}" for kind, d in cases], ylim=(0, 1.08))
        ax.grid(axis="y", color="#e5e7eb", zorder=0)
    axes[0].set_ylabel("Media de tres semillas ± DE muestral")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.89), ncol=2, frameon=False)
    fig.suptitle(f"Reconocimiento en TEST · {BASE_NAMES[base]}", fontsize=16)
    fig.subplots_adjust(top=0.75, bottom=0.19, wspace=0.11)
    _write_figure(fig, path)


def _read_run(root, configs, data, frozen, case, seed):
    base, encoder, d = case
    run = root / f"semilla-{seed}" / f"{base}-{encoder}-d{d}"
    config = _read_json(run / "configuracion.json")
    result = _read_json(run / "metricas.json")
    if ((config["base"], config["encoder"], config["d"], config["seed"]) != (*case, seed)
            or config["seleccion_sha256"] != frozen["seleccion_sha256"]
            or config["classes"] != data["classes"].tolist()):
        raise ValueError(f"La corrida {run} no coincide con la selección o con la base.")
    if not (run / "encoder.pt").is_file() or not (run / "normalizacion.npz").is_file():
        raise FileNotFoundError(f"Faltan pesos o normalización en {run}.")
    if not np.isfinite(result["encoder"]["test_mse"]):
        raise ValueError(f"MSE inválido en {run}.")
    predictions = {}
    for kind in CLASSIFIERS:
        model = result["classifiers"][kind]
        selected = configs[(*case, kind)]
        best = _read_json(run / kind / "best.json")
        with np.load(run / kind / "predicciones.npz", allow_pickle=False) as stored:
            indices, real, predicted = (stored[key] for key in ("indices", "real", "predicted"))
        classes = len(config["classes"])
        if (not np.array_equal(indices, data["test"]) or not np.array_equal(real, data["y"][indices])
                or predicted.shape != real.shape or not np.all((0 <= predicted) & (predicted < classes))):
            raise ValueError(f"Predicciones o partición incompatibles en {run / kind}.")
        if ((model["params"], model["trial_g4"]) != (selected["params"], selected["trial"])
                or best["params"] != selected["params"] or not (run / kind / best["checkpoint"]).is_file()
                or model["test"] != metrics(real, predicted, classes)):
            raise ValueError(f"El checkpoint o las métricas no coinciden en {run / kind}.")
        if seed == SEEDS[0] and model["validation"]["macro_f1"] != selected["val_macro_f1"]:
            raise ValueError(f"La repetición con semilla 42 difiere de G4 en {run / kind}.")
        predictions[kind] = real == predicted
    return run, result, predictions


def build_evidence(root, data_dir):
    frozen = _read_json(root / "seleccion.json")
    execution = _read_json(root / "ejecucion.json")
    configs = {(w["base"], w["encoder"], w["d"], w["clasificador"]): w for w in frozen["ganadores"]}
    if execution["evaluaciones_test"] != len(configs) * len(SEEDS):
        raise ValueError("Faltan evaluaciones finales.")
    output = root / "evidencia"
    output.mkdir(exist_ok=True)
    details, summaries, reconstructions, paired, index = [], [], [], [], []
    overview = {}
    for base in BASES:
        data_path = data_dir / f"{base}.npz"
        if frozen["bases_sha256"][base] != _sha256(data_path):
            raise ValueError(f"La base {base} cambió desde la evaluación.")
        with np.load(data_path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in ("classes", "test", "y")}
        for encoder, dimension in product(ENCODERS, DIMENSIONS):
            case = base, encoder, dimension
            key = {"base": base, "encoder": encoder, "dimension": dimension}
            runs, folders = {}, {}
            for seed in SEEDS:
                run, result, correct = _read_run(root, configs, data, frozen, case, seed)
                runs[seed], folders[seed] = result, run
                cnn, fcn = (result["classifiers"][kind]["test"] for kind in CLASSIFIERS)
                only_cnn = int(np.count_nonzero(correct["cnn1d"] & ~correct["fcn1d"]))
                only_fcn = int(np.count_nonzero(correct["fcn1d"] & ~correct["cnn1d"]))
                paired.append({
                    **key, "semilla": seed, "fotos_test": len(data["test"]),
                    "aciertos_ambos": int(np.count_nonzero(correct["cnn1d"] & correct["fcn1d"])),
                    "aciertos_solo_cnn": only_cnn, "aciertos_solo_fcn": only_fcn,
                    "errores_ambos": int(np.count_nonzero(~correct["cnn1d"] & ~correct["fcn1d"])),
                    "delta_cnn_menos_fcn_macro_f1": cnn["macro_f1"] - fcn["macro_f1"],
                    "delta_cnn_menos_fcn_accuracy": cnn["accuracy"] - fcn["accuracy"],
                })
                for kind in CLASSIFIERS:
                    row = result["classifiers"][kind]
                    details.append({
                        **key, "clasificador": kind, "semilla": seed, "fotos_test": len(data["test"]),
                        "trial_g4": row["trial_g4"], "mejor_epoca_clasificador": row["best_epoch"],
                        "macro_f1": row["test"]["macro_f1"], "accuracy": row["test"]["accuracy"],
                        "mse_por_pixel": result["encoder"]["test_mse"],
                        "segundos_encoder": result["encoder"]["seconds"], "segundos_clasificador": row["seconds"],
                        "segundos_test_encoder": result["encoder"]["test_seconds"], "segundos_test_clasificador": row["test_seconds"],
                        "parametros_encoder": result["encoder"]["parameters"], "parametros_clasificador": row["parameters"],
                        "dispositivo": row["device"]["device"], "equipo": row["device"]["processor"],
                        "hilos": row["device"]["threads"], "corrida": run.relative_to(root).as_posix(),
                    })
            encoder_rows = [result["encoder"] for result in runs.values()]
            reconstructions.append({
                **key, "semillas": len(SEEDS), "parametros": encoder_rows[0]["parameters"],
                "parametros_inferencia": encoder_rows[0]["inference_parameters"],
                **_stats("mse_por_pixel", [row["test_mse"] for row in encoder_rows]),
                **_stats("segundos_encoder", [row["seconds"] for row in encoder_rows]),
                **_stats("segundos_test_encoder", [row["test_seconds"] for row in encoder_rows]),
            })
            for kind in CLASSIFIERS:
                group = [result["classifiers"][kind] for result in runs.values()]
                summaries.append({
                    **key, "clasificador": kind, "semillas": len(SEEDS),
                    "parametros": group[0]["parameters"],
                    **_stats("macro_f1", [row["test"]["macro_f1"] for row in group]),
                    **_stats("accuracy", [row["test"]["accuracy"] for row in group]),
                    **_stats("segundos_clasificador", [row["seconds"] for row in group]),
                    **_stats("segundos_test_clasificador", [row["test_seconds"] for row in group]),
                })
            figures = _plots(output / "figuras" / base / f"{encoder}-d{dimension}", folders[SEEDS[0]], case, runs)
            index.append({
                **key,
                "corridas": {str(seed): path.relative_to(root).as_posix() for seed, path in folders.items()},
                "figuras": {name: path.relative_to(output).as_posix() for name, path in figures.items()},
            })
        path = output / "figuras" / base / "comparacion-test.png"
        _comparison(path, base, summaries)
        overview[base] = path.relative_to(output).as_posix()

    tables = {
        "resultados-por-semilla.csv": details, "resumen-clasificacion.csv": summaries,
        "resumen-reconstruccion.csv": reconstructions, "comparacion-pareada.csv": paired,
    }
    for name, rows in tables.items():
        _write_csv(output / name, rows)
    save_json(output / "indice.json", {
        "seleccion": "../seleccion.json", "evaluaciones": len(details), "tablas": list(tables),
        "figuras_comparativas": overview, "representaciones": index,
    })
    with atomic_output(output / "INDICE.md", "w", encoding="utf-8") as file:
        file.write("# Evidencia de la evaluación final\n\n")
        file.write("Las tablas resumen TEST con las semillas 42, 123 y 2026. La DE es muestral. ")
        file.write("Las reconstrucciones y las curvas ilustran la semilla 42. Las confusiones agrupan las tres semillas ")
        file.write("y se normalizan por identidad real. PCA se ajustó a los códigos de TRAIN de la semilla 42.\n\n")
        file.write("- [Resultados por semilla](resultados-por-semilla.csv)\n")
        file.write("- [Resumen de reconocimiento](resumen-clasificacion.csv)\n")
        file.write("- [Resumen de reconstrucción](resumen-reconstruccion.csv)\n")
        file.write("- [Comparación pareada CNN y FCN](comparacion-pareada.csv)\n")
        file.write("- [Índice de corridas y figuras](indice.json)\n\n")
        for base, path in overview.items():
            file.write(f"## {BASE_NAMES[base]}\n\n")
            file.write(f"- [Comparación de macro-F1 y accuracy]({path})\n")
            for item in index:
                if item["base"] != base:
                    continue
                folder = item["figuras"]
                line = f'{item["encoder"].upper()} · d={item["dimension"]}'
                links = ", ".join(f"[{name}]({folder[key]})" for key, name in (
                    ("reconstrucciones", "reconstrucciones"), ("curvas", "curvas"),
                    ("pca-train", "PCA de TRAIN"), ("confusiones", "matrices de confusión"),
                ))
                file.write(f"- **{line}**. {links}.\n")
            file.write("\n")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrida", type=Path, required=True)
    parser.add_argument("--datos", type=Path, default=Path("data"))
    args = parser.parse_args()
    print(f"Evidencia en {build_evidence(args.corrida, args.datos)}")


if __name__ == "__main__":
    main()
