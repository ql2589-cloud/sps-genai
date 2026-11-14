"""Unconditional DDPM for CIFAR-10 images normalized to [-1, 1]."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Interleaved sin/cos with frequency 10000 ** (-2i / dim)."""

    def __init__(self, dim=128):
        super().__init__()
        if dim < 2 or dim % 2:
            raise ValueError("Embedding dimension must be positive and even.")
        frequencies = torch.exp(-math.log(10000) * torch.arange(0, dim, 2) / dim)
        self.register_buffer("frequencies", frequencies)

    def forward(self, timesteps):
        angles = timesteps.float()[:, None] * self.frequencies[None, :]
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.GroupNorm(8, in_channels), nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_channels))
        self.conv2 = nn.Sequential(
            nn.GroupNorm(8, out_channels), nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.skip = (nn.Identity() if in_channels == out_channels
                     else nn.Conv2d(in_channels, out_channels, 1))

    def forward(self, x, time_embedding):
        h = self.conv1(x) + self.time_projection(time_embedding)[:, :, None, None]
        return self.conv2(h) + self.skip(x)


class DiffusionUNet(nn.Module):
    """Predict noise with two downsampling stages: 32 -> 16 -> 8."""

    def __init__(self, base_channels=32, time_dim=128):
        super().__init__()
        if base_channels < 8 or base_channels % 8:
            raise ValueError("base_channels must be a positive multiple of 8.")
        c = base_channels
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim), nn.Linear(time_dim, time_dim),
            nn.SiLU(), nn.Linear(time_dim, time_dim),
        )
        self.input_conv = nn.Conv2d(3, c, 3, padding=1)
        self.encoder1 = ResidualBlock(c, c, time_dim)
        self.down1 = nn.Conv2d(c, c * 2, 4, stride=2, padding=1)
        self.encoder2 = ResidualBlock(c * 2, c * 2, time_dim)
        self.down2 = nn.Conv2d(c * 2, c * 4, 4, stride=2, padding=1)
        self.middle = ResidualBlock(c * 4, c * 4, time_dim)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 4, stride=2, padding=1)
        self.decoder2 = ResidualBlock(c * 4, c * 2, time_dim)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 4, stride=2, padding=1)
        self.decoder1 = ResidualBlock(c * 2, c, time_dim)
        self.output = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(),
                                    nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, x, timesteps):
        embedding = self.time_embedding(timesteps)
        skip1 = self.encoder1(self.input_conv(x), embedding)
        skip2 = self.encoder2(self.down1(skip1), embedding)
        h = self.middle(self.down2(skip2), embedding)
        h = self.decoder2(torch.cat((self.up2(h), skip2), dim=1), embedding)
        h = self.decoder1(torch.cat((self.up1(h), skip1), dim=1), embedding)
        return self.output(h)


class DiffusionModel(nn.Module):
    """Noise-prediction training and ancestral DDPM sampling.

    Index 0 is the first noisy state; the state before it is the clean image.
    Defaults are implementation choices, not prescribed assignment settings.
    """

    def __init__(self, timesteps=1000, base_channels=32, time_dim=128):
        super().__init__()
        if timesteps < 2:
            raise ValueError("timesteps must be at least 2.")
        self.timesteps = timesteps
        self.unet = DiffusionUNet(base_channels, time_dim)
        betas = torch.linspace(1e-4, 0.02, timesteps)
        alphas = 1 - betas
        alpha_bars = alphas.cumprod(0)
        previous_alpha_bars = torch.cat((torch.ones(1), alpha_bars[:-1]))
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("posterior_variance",
                             betas * (1 - previous_alpha_bars) / (1 - alpha_bars))

    def forward(self, noisy_images, timesteps):
        return self.unet(noisy_images, timesteps)

    def add_noise(self, clean_images, timesteps, noise=None):
        if noise is None:
            noise = torch.randn_like(clean_images)
        alpha_bar = self.alpha_bars[timesteps][:, None, None, None]
        noisy_images = alpha_bar.sqrt() * clean_images + (1 - alpha_bar).sqrt() * noise
        return noisy_images, noise

    def training_loss(self, clean_images):
        timesteps = torch.randint(self.timesteps, (clean_images.shape[0],),
                                  device=clean_images.device)
        noisy_images, noise = self.add_noise(clean_images, timesteps)
        return F.mse_loss(self(noisy_images, timesteps), noise)

    @torch.inference_mode()
    def sample(self, num_images=1):
        """Return RGB tensors in [-1, 1]; meaningful images require training."""
        if num_images < 1:
            raise ValueError("num_images must be positive.")
        was_training = self.training
        self.eval()
        try:
            images = torch.randn(num_images, 3, 32, 32, device=self.betas.device)
            for step in reversed(range(self.timesteps)):
                t = torch.full((num_images,), step, device=images.device, dtype=torch.long)
                predicted_noise = self(images, t)
                mean = (images - self.betas[step] / (1 - self.alpha_bars[step]).sqrt()
                        * predicted_noise) / self.alphas[step].sqrt()
                images = mean
                if step > 0:
                    images = images + self.posterior_variance[step].sqrt() * torch.randn_like(images)
            return images.clamp(-1, 1)
        finally:
            self.train(was_training)
