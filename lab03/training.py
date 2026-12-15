"""Entrenamiento con selección en validación y evaluación sin gradientes."""

import math
import platform
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import chain
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .autoencoders import adversarial_step, create_autoencoder


@dataclass(frozen=True)
class Budget:
    encoder_epochs: int = 30
    classifier_epochs: int = 50
    trials: int = 10
    patience: int = 10
    encoder_batch: int = 32
    encoder_lr: float = 1e-3
    beta: float = 0.1
    adversarial_weight: float = 0.1
    adversarial_lr: float = 1e-4


def make_loader(inputs, labels, batch_size, seed, shuffle=False):
    return DataLoader(
        TensorDataset(torch.from_numpy(inputs), torch.from_numpy(labels)),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
    )


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def device_info(device):
    processor = (torch.cuda.get_device_name(device) if device.type == "cuda"
                 else platform.processor() or platform.machine())
    return {"device": str(device), "processor": processor, "platform": platform.platform(),
            "threads": torch.get_num_threads()}


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def require_finite(values):
    if not all(math.isfinite(value) for value in values):
        raise FloatingPointError("El entrenamiento produjo pérdidas o métricas no finitas.")


def _encoder_optimizer(model, kind, budget):
    if kind != "caae":
        return torch.optim.Adam(model.parameters(), lr=budget.encoder_lr)
    return (
        torch.optim.Adam(chain(model.encoder.parameters(), model.decoder.parameters()), lr=budget.encoder_lr),
        torch.optim.Adam(model.discriminator.parameters(), lr=budget.adversarial_lr),
        torch.optim.Adam(model.encoder.parameters(), lr=budget.adversarial_lr),
    )


def _encoder_step(model, images, kind, optimizer, budget):
    if kind == "caae":
        return adversarial_step(model, images, optimizer, budget.adversarial_weight)
    optimizer.zero_grad(set_to_none=True)
    if kind == "cvae":
        loss, mse, kl = model.variational_loss(images, budget.beta)
        values = {"mse": mse.item(), "kl": kl.item(), "loss": loss.item()}
    else:
        loss = F.mse_loss(model(images), images)
        values = {"mse": loss.item()}
    loss.backward()
    optimizer.step()
    return values


@torch.inference_mode()
def reconstruction_mse(model, loader, device):
    model.eval()
    total = 0.0
    for images, _ in loader:
        images = images.to(device)
        total += F.mse_loss(model(images), images).item() * len(images)
    return total / len(loader.dataset)


def fit_autoencoder(kind, dimension, train_data, val_data, seed, device, budget):
    seed_everything(seed)
    model = create_autoencoder(kind, dimension).to(device)
    optimizer = _encoder_optimizer(model, kind, budget)
    train = make_loader(*train_data, budget.encoder_batch, seed, shuffle=True)
    val = make_loader(*val_data, budget.encoder_batch, seed)
    history = []
    best = float("inf")
    best_epoch = 0
    started = perf_counter()
    for epoch in range(1, budget.encoder_epochs + 1):
        model.train()
        totals = defaultdict(float)
        for images, _ in train:
            values = _encoder_step(model, images.to(device), kind, optimizer, budget)
            require_finite(values.values())
            for name, value in values.items():
                totals[name] += value * len(images)
        val_mse = reconstruction_mse(model, val, device)
        require_finite([val_mse])
        history.append({"epoch": epoch, "val_mse": val_mse, **{
            f"train_{name}": total / len(train.dataset) for name, total in totals.items()
        }})
        if val_mse < best:
            best, best_epoch, best_state = val_mse, epoch, cpu_state(model)
        if epoch - best_epoch >= budget.patience:
            break
    model.load_state_dict(best_state)
    model.eval().requires_grad_(False)
    return model, {
        "seconds": perf_counter() - started, "parameters": parameter_count(model),
        "inference_parameters": sum(parameter_count(module) for name, module in model.named_children()
                                    if name != "discriminator"),
        "device": device_info(device), "best_epoch": best_epoch, "val_mse": best, "history": history,
    }


@torch.inference_mode()
def encode_split(model, data, seed, device, batch_size=32):
    model.eval()
    loader = make_loader(*data, batch_size, seed)
    return torch.cat([model.encode(images.to(device)).cpu() for images, _ in loader]).numpy()


def normalize_train_val(train, val):
    mean = train.mean(axis=0, keepdims=True)
    std = np.maximum(train.std(axis=0, keepdims=True), 1e-6)
    return (train - mean) / std, (val - mean) / std, mean, std


def metrics(real, predicted, classes):
    counts = np.bincount(classes * real + predicted, minlength=classes**2).reshape(classes, classes)
    denominator = np.maximum(counts.sum(0) + counts.sum(1), 1)
    return {
        "macro_f1": float((2 * counts.diagonal() / denominator).mean()),
        "accuracy": float(np.trace(counts) / counts.sum()),
        "confusion": counts.tolist(),
    }


def classifier_logits(model, codes, classes):
    logits = model(codes.unsqueeze(1))
    if logits.shape != (len(codes), classes):
        raise ValueError(f"Se esperaban logits [{len(codes)},{classes}], recibido {tuple(logits.shape)}.")
    return logits


@torch.inference_mode()
def classifier_predictions(model, loader, classes, device):
    model.eval()
    predictions, real = [], []
    for codes, labels in loader:
        logits = classifier_logits(model, codes.to(device), classes)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("El clasificador produjo logits no finitos.")
        predictions.append(logits.argmax(1).cpu())
        real.append(labels)
    return torch.cat(real).numpy(), torch.cat(predictions).numpy()


def classifier_metrics(model, loader, classes, device):
    real, predictions = classifier_predictions(model, loader, classes, device)
    return metrics(real, predictions, classes)


def fit_classifier(factory, kind, dimension, classes, codes, params, seed, device, budget, trial=None):
    seed_everything(seed)
    model_params = {name: params[name] for name in ("width", "kernel", "dropout") if name in params}
    model = factory(kind, dimension, classes, model_params).to(device)
    train = make_loader(codes["train"], codes["y_train"], params["batch_size"], seed, shuffle=True)
    val = make_loader(codes["val"], codes["y_val"], params["batch_size"], seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    history = []
    best_score, best_epoch = -1.0, 0
    started = perf_counter()
    for epoch in range(1, budget.classifier_epochs + 1):
        model.train()
        total = 0.0
        for z, labels in train:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(classifier_logits(model, z.to(device), classes), labels.to(device))
            value = loss.item()
            require_finite([value])
            loss.backward()
            optimizer.step()
            total += value * len(z)
        val_metrics = classifier_metrics(model, val, classes, device)
        score = val_metrics["macro_f1"]
        history.append({"epoch": epoch, "train_loss": total / len(train.dataset),
                        "val_macro_f1": score, "val_accuracy": val_metrics["accuracy"]})
        if score > best_score:
            best_score, best_epoch, best_state = score, epoch, cpu_state(model)
        if trial is not None:
            trial.set_user_attr("best_epoch", best_epoch)
            trial.set_user_attr("best_val_macro_f1", best_score)
            trial.set_user_attr("seconds", perf_counter() - started)
            trial.report(score, step=epoch)
            if trial.should_prune():
                from optuna import TrialPruned

                raise TrialPruned()
        if epoch - best_epoch >= budget.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "params": dict(params), "seed": seed, "seconds": perf_counter() - started,
        "device": device_info(device), "parameters": parameter_count(model),
        "best_epoch": best_epoch, "validation": classifier_metrics(model, val, classes, device),
        "history": history,
    }
