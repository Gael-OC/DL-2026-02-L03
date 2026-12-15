# este archivo es de prueba y no es necesario en el ZIP final, ejecutar desde la carpeta lab03/
import torch
import torch.nn as nn
from clasificadores import crear_clasificador

def total_params(modelo: nn.Module) -> int:
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


criterio = nn.CrossEntropyLoss()
etiquetas = torch.tensor([0, 1, 2, 4], dtype=torch.int64)
config_cnn = {"width": 16, "kernel": 3, "dropout": 0.2}
config_fcn = {"width": 16}

for d in (32, 64):
    generador = torch.Generator().manual_seed(42)
    codigos = torch.randn(4, 1, d, generator=generador, dtype=torch.float32)

    for tipo, params in (("cnn1d", config_cnn), ("fcn1d", config_fcn)):
        torch.manual_seed(42)
        modelo = crear_clasificador(tipo, d=d, C=5, params=params)
        optimizador = torch.optim.Adam(modelo.parameters(), lr=1e-3)

        modelo.train()
        optimizador.zero_grad()
        logits = modelo(codigos)
        assert logits.shape == (4, 5), f"Forma inesperada en {tipo} (d={d}): {logits.shape}"

        perdida = criterio(logits, etiquetas)
        perdida.backward()
        optimizador.step()

        print(
            f"d={d} | tipo={tipo:5s} | logits={tuple(logits.shape)} | "
            f"loss={perdida.item():.4f} | params={total_params(modelo)}"
        )