"""Autoencoders con el mismo tronco de convoluciones y decodificador."""

import torch
from torch import nn
from torch.nn import functional as F

ENCODERS = ("cae", "cvae", "caae")
DIMENSIONS = (32, 64)


class DeterministicEncoder(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.features = convolutional_features()
        self.projection = nn.Linear(64 * 8 * 8, dimension)

    def forward(self, images):
        return self.projection(self.features(images))


def convolutional_features():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
        nn.Flatten(),
    )


def image_decoder(dimension):
    return nn.Sequential(
        nn.Linear(dimension, 64 * 8 * 8), nn.ReLU(),
        nn.Unflatten(1, (64, 8, 8)),
        nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
        nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
        nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1), nn.Sigmoid(),
    )


class CAE(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.encoder = DeterministicEncoder(dimension)
        self.decoder = image_decoder(dimension)

    def encode(self, images):
        return self.encoder(images)

    def forward(self, images):
        return self.decoder(self.encode(images))


class CVAE(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.encoder = convolutional_features()
        self.mu = nn.Linear(64 * 8 * 8, dimension)
        self.logvar = nn.Linear(64 * 8 * 8, dimension)
        self.decoder = image_decoder(dimension)

    def encode(self, images):
        """Devuelve la media latente para reconocimiento."""
        return self.mu(self.encoder(images))

    def forward(self, images):
        return self.decoder(self.encode(images))

    def variational_loss(self, images, beta=0.1):
        """Muestrea el código y devuelve la pérdida, el MSE por píxel y KL."""
        features = self.encoder(images)
        mu = self.mu(features)
        logvar = self.logvar(features)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        reconstructed = self.decoder(z)
        squared_error = (reconstructed - images).square().flatten(1).sum(1).mean()
        kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(dim=1)).mean()
        return squared_error + beta * kl, squared_error / images[0].numel(), kl


class CAAE(CAE):
    def __init__(self, dimension):
        super().__init__(dimension)
        self.discriminator = nn.Sequential(
            nn.Linear(dimension, 64), nn.LeakyReLU(0.2), nn.Linear(64, 1),
        )


def create_autoencoder(kind, dimension):
    if dimension not in DIMENSIONS:
        raise ValueError(f"Dimensión no soportada: {dimension}")
    model_class = {"cae": CAE, "cvae": CVAE, "caae": CAAE}.get(kind)
    if model_class is None:
        raise ValueError(f"Autoencoder no soportado: {kind}")
    return model_class(dimension)


def adversarial_step(model, images, optimizers, adversarial_weight=0.1):
    """Actualiza por fases la reconstrucción, el discriminador y el encoder."""
    reconstruction_optimizer, discriminator_optimizer, encoder_optimizer = optimizers
    reconstruction_optimizer.zero_grad(set_to_none=True)
    reconstruction_loss = F.mse_loss(model(images), images)
    reconstruction_loss.backward()
    reconstruction_optimizer.step()

    discriminator_optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        codes = model.encode(images)
    prior_logits = model.discriminator(torch.randn_like(codes))
    fake_logits = model.discriminator(codes)
    discriminator_loss = (
        F.binary_cross_entropy_with_logits(prior_logits, torch.ones_like(prior_logits))
        + F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
    )
    discriminator_loss.backward()
    discriminator_optimizer.step()

    encoder_optimizer.zero_grad(set_to_none=True)
    generated_logits = model.discriminator(model.encode(images))
    adversarial_loss = F.binary_cross_entropy_with_logits(
        generated_logits, torch.ones_like(generated_logits)
    )
    encoder_parameters = tuple(p for p in model.encoder.parameters() if p.requires_grad)
    torch.autograd.backward(adversarial_weight * adversarial_loss, inputs=encoder_parameters)
    encoder_optimizer.step()

    return {
        "mse": reconstruction_loss.item(),
        "disc_loss": discriminator_loss.item(),
        "adv_loss": adversarial_loss.item(),
    }
