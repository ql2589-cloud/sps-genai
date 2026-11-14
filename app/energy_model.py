import math

import torch
from torch import nn


class EnergyModel(nn.Module):
    """Assign one scalar energy to each 32x32 RGB image."""

    def __init__(self, base_channels=32):
        super().__init__()
        c = base_channels

        self.network = nn.Sequential(
            nn.Conv2d(3, c, 3, padding=1),
            nn.SiLU(),

            nn.Conv2d(c, c * 2, 4, stride=2, padding=1),
            nn.SiLU(),

            nn.Conv2d(c * 2, c * 4, 4, stride=2, padding=1),
            nn.SiLU(),

            nn.Flatten(),
            nn.Linear(c * 4 * 8 * 8, c * 4),
            nn.SiLU(),
            nn.Linear(c * 4, 1),
        )

    def forward(self, images):
        return self.network(images).squeeze(-1)


def langevin_sample(
    model,
    initial_images,
    steps=60,
    step_size=0.1,
    noise_std=0.01,
):
    """Sample images while keeping model parameters fixed.

    Update:
        x <- x - step_size * gradient(E(x)) + noise_std * noise

    Pixel values are constrained to [-1, 1].
    The defaults are implementation choices, not PDF requirements.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    if not math.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be finite and positive")
    if not math.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and non-negative")

    images = initial_images.detach().clone().clamp(-1, 1)

    parameters = list(model.parameters())
    original_flags = [
        parameter.requires_grad
        for parameter in parameters
    ]
    was_training = model.training

    try:
        model.eval()

        # Sampling updates images, rather than network weights.
        for parameter in parameters:
            parameter.requires_grad_(False)

        with torch.enable_grad():
            for _ in range(steps):
                images = images.detach().requires_grad_(True)

                energy = model(images).sum()
                gradient = torch.autograd.grad(
                    energy,
                    images,
                )[0]

                if not torch.isfinite(gradient).all().item():
                    raise RuntimeError(
                        "Non-finite image gradient during sampling"
                    )

                with torch.no_grad():
                    images = (
                        images
                        - step_size * gradient
                        + noise_std * torch.randn_like(images)
                    )
                    images.clamp_(-1, 1)

        return images.detach()

    finally:
        # Restore the model so normal training can continue.
        for parameter, flag in zip(
            parameters,
            original_flags,
        ):
            parameter.requires_grad_(flag)

        model.train(was_training)