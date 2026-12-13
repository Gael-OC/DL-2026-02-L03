# lab03/clasificadores.py
from __future__ import annotations

import torch
import torch.nn as nn

#solo puede ejecutarse en linux
from tsai.models.FCN import FCN

class CNN1DLatente(nn.Module):
    """CNN 1D propia para vectores latentes normalizados de forma [B, 1, d]."""

    def __init__(
        self,
        d: int,
        num_classes: int,
        width: int = 16,
        kernel: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if d not in (32, 64) and d <= 0:
            raise ValueError(f"d inválido: {d}")
        if num_classes <= 1:
            raise ValueError(f"C debe ser mayor que 1, recibido: {num_classes}")
        if width not in (16, 32):
            raise ValueError(f"width inválido para cnn1d: {width}")
        if kernel not in (3, 5):
            raise ValueError(f"kernel inválido para cnn1d: {kernel}")
        if dropout not in (0.0, 0.2, 0.4):
            raise ValueError(f"dropout inválido para cnn1d: {dropout}")

        self.d = d
        self.num_classes = num_classes
        padding = kernel // 2
        mid_channels = width * 2

        capas_conv: list[nn.Module] = [
            nn.Conv1d(1, width, kernel_size=kernel, stride=1, padding=padding, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
            nn.Conv1d(width, mid_channels, kernel_size=kernel, stride=1, padding=padding, bias=False),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Flatten(start_dim=1),
        ]
        if dropout > 0.0:
            capas_conv.append(nn.Dropout(p=dropout))
        capas_conv.append(nn.Linear(mid_channels * d, num_classes))

        self.net = nn.Sequential(*capas_conv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != 1 or x.shape[2] != self.d:
            raise ValueError(
                f"Se esperaba entrada de forma [B, 1, {self.d}], recibido: {tuple(x.shape)}"
            )
        return self.net(x)


def crear_clasificador(tipo: str, d: int, C: int, params: dict | None = None) -> nn.Module:
    """Construye y retorna un clasificador ('cnn1d' o 'fcn1d') para entrada [B, 1, d]."""
    if not isinstance(tipo, str):
        raise ValueError(f"tipo debe ser str, recibido: {type(tipo).__name__}")
    params = params or {}
    tipo_limpio = tipo.strip().lower()

    if tipo_limpio == "cnn1d":
        width = int(params.get("width", 16))
        kernel = int(params.get("kernel", 3))
        dropout = float(params.get("dropout", 0.2))
        return CNN1DLatente(d=d, num_classes=C, width=width, kernel=kernel, dropout=dropout)

    if tipo_limpio == "fcn1d":
        width = int(params.get("width", 16))
        if width not in (16, 32):
            raise ValueError(f"width inválido para fcn1d: {width}")
        if C <= 1:
            raise ValueError(f"C debe ser mayor que 1, recibido: {C}")
        return FCN(
            c_in=1,
            c_out=C,
            layers=[width, 2 * width, width],
            kss=[7, 5, 3],
        )

    raise ValueError(f"Tipo de clasificador no soportado: {tipo!r}. Use 'cnn1d' o 'fcn1d'.")