"""Comprueba la corrida sintética y los artefactos que deja el ejecutor."""

import csv
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import optuna
import torch

from .autoencoders import create_autoencoder
from .data import SEED
from .ejecutor import load_data, main, train_val_data
from .training import encode_split


class EjecutorTests(unittest.TestCase):
    def test_corrida_sintetica_con_dos_estudios_y_normalizacion_de_train(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "corrida"
            args = ["ejecutor", "--base", "sintetica", "--encoder", "cvae", "--dimension", "64",
                    "--clasificador", "cnn1d", "--clasificador", "fcn1d", "--salida", str(output)]
            with patch.object(sys, "argv", args):
                main()

            data = load_data("sintetica", Path(directory))
            train, _ = train_val_data(data)
            encoder = create_autoencoder("cvae", 64)
            encoder.load_state_dict(torch.load(output / "encoder.pt", weights_only=True))
            codes = encode_split(encoder, train, SEED, torch.device("cpu"))
            with np.load(output / "normalizacion.npz") as stats:
                self.assertEqual(set(stats.files), {"mean", "std", "train", "val"})
                np.testing.assert_array_equal(stats["train"], data["train"])
                np.testing.assert_array_equal(stats["val"], data["val"])
                np.testing.assert_allclose(stats["mean"], codes.mean(axis=0, keepdims=True))
                np.testing.assert_allclose(stats["std"], np.maximum(codes.std(axis=0, keepdims=True), 1e-6))

            metrics = json.loads((output / "metricas.json").read_text())
            self.assertEqual(set(metrics["classifiers"]), {"cnn1d", "fcn1d"})
            for kind, best in metrics["classifiers"].items():
                with self.subTest(classifier=kind):
                    study_dir = output / kind
                    study = optuna.load_study(study_name=kind, storage=f"sqlite:///{study_dir / 'study.sqlite3'}")
                    self.assertEqual(len(study.trials), 2)
                    self.assertTrue(study.trials[0].user_attrs["baseline"])
                    self.assertEqual(best["counts"], {"COMPLETE": 2, "PRUNED": 0, "FAIL": 0})
                    winner = min(study.trials, key=lambda trial: (-trial.value, trial.number))
                    self.assertEqual(best["trial"], winner.number)
                    self.assertEqual(best["val_macro_f1"], winner.value)
                    self.assertTrue((study_dir / best["checkpoint"]).is_file())
                    with (study_dir / "trials.csv").open(newline="") as file:
                        rows = list(csv.DictReader(file))
                    self.assertEqual([row["state"] for row in rows], ["COMPLETE", "COMPLETE"])
                    for row, trial in zip(rows, study.trials):
                        self.assertEqual(trial.user_attrs["seed"], SEED)
                        self.assertEqual(int(row["seed"]), SEED)
                        self.assertEqual(int(row["best_epoch"]), trial.user_attrs["best_epoch"])
                        self.assertEqual(float(row["best_val_macro_f1"]), trial.value)
