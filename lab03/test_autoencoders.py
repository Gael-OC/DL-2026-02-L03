"""Pruebas sintéticas de G2 con `python -m unittest -v lab03.test_autoencoders`."""

import unittest
from io import BytesIO
from math import isfinite

import torch
from torch.nn import functional as F

from lab03.autoencoders import (
    DIMENSIONS,
    ENCODERS,
    adversarial_step,
    create_autoencoder,
)


class AutoencoderTests(unittest.TestCase):
    def assert_finite_gradients(self, parameters):
        gradients = [parameter.grad for parameter in parameters]
        for gradient in gradients:
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
        self.assertTrue(any(torch.count_nonzero(gradient) for gradient in gradients))

    def test_train_and_reload_each_model_at_both_dimensions(self):
        for kind in ENCODERS:
            for dimension in DIMENSIONS:
                with self.subTest(model=kind, dimension=dimension):
                    torch.manual_seed(42)
                    images = torch.rand(4, 1, 64, 64)
                    model = create_autoencoder(kind, dimension)
                    if kind == "caae":
                        self.check_adversarial_step(model, images)
                    else:
                        optimizer = torch.optim.Adam(model.parameters())
                        if kind == "cvae":
                            loss, mse, kl = model.variational_loss(images)
                            self.assertTrue(torch.isfinite(torch.stack((loss, mse, kl))).all())
                            self.assertGreater(kl.item(), 0)
                            torch.testing.assert_close(loss, mse * images[0].numel() + 0.1 * kl)
                        else:
                            loss = F.mse_loss(model(images), images)
                        self.assertTrue(torch.isfinite(loss))
                        loss.backward()
                        self.assert_finite_gradients(model.parameters())
                        if kind == "cvae":
                            self.assert_finite_gradients(model.logvar.parameters())
                        optimizer.step()

                    with torch.inference_mode():
                        model.eval()
                        codes = model.encode(images)
                        reconstruction = model(images)
                        self.assertEqual(codes.shape, (4, dimension))
                        self.assertTrue(torch.isfinite(codes).all())
                        self.assertEqual(reconstruction.shape, images.shape)
                        self.assertTrue(((0 <= reconstruction) & (reconstruction <= 1)).all())
                        if kind == "cvae":
                            torch.testing.assert_close(codes, model.mu(model.encoder(images)))

                        with BytesIO() as checkpoint:
                            torch.save(model.state_dict(), checkpoint)
                            checkpoint.seek(0)
                            reloaded = create_autoencoder(kind, dimension).eval()
                            reloaded.load_state_dict(torch.load(checkpoint, weights_only=True))
                        torch.testing.assert_close(reloaded.encode(images), codes, rtol=0, atol=0)
                        torch.testing.assert_close(reloaded(images), reconstruction, rtol=0, atol=0)
                        if kind == "caae":
                            torch.testing.assert_close(reloaded.discriminator(codes), model.discriminator(codes))

    def check_adversarial_step(self, model, images):
        encoder = list(model.encoder.parameters())
        decoder = list(model.decoder.parameters())
        discriminator = list(model.discriminator.parameters())
        groups = (encoder, decoder, discriminator)
        previous = [[parameter.detach().clone() for parameter in group] for group in groups]
        updates = []

        def record_update(optimizer, _args, _kwargs):
            self.assert_finite_gradients(optimizer.param_groups[0]["params"])
            current = [[parameter.detach().clone() for parameter in group] for group in groups]
            updates.append(tuple(
                any(not torch.equal(before, after) for before, after in zip(old, new))
                for old, new in zip(previous, current)
            ))
            previous[:] = current

        optimizers = tuple(torch.optim.Adam(params) for params in (encoder + decoder, discriminator, encoder))
        for optimizer in optimizers:
            optimizer.register_step_post_hook(record_update)

        losses = adversarial_step(model, images, optimizers)
        self.assertTrue(all(isfinite(value) and value > 0 for value in losses.values()))
        self.assertEqual(updates, [(True, True, False), (False, False, True), (True, False, False)])
