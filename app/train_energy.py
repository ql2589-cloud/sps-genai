import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from app.energy_model import EnergyModel, langevin_sample


BASE_DIR = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")

    torch.manual_seed(42)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Training device: {device}", flush=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5),
        ),
    ])

    dataset = datasets.CIFAR10(
        root=str(BASE_DIR / "data"),
        train=True,
        download=True,
        transform=transform,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    config = {"base_channels": 32}
    sampling = {
        "steps": 60,
        "step_size": 10.0,
        "noise_std": 0.005,
    }

    checkpoint_path = BASE_DIR / "energy_checkpoint.pth"
    weights_path = BASE_DIR / "energy_model.pth"
    checkpoint = None

    if args.resume:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        config = checkpoint["config"]
        sampling = checkpoint["sampling"]

    model = EnergyModel(**config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0001,
        betas=(0.0, 0.999),
    )

    # Reuse previous samples, with some fresh random starts.
    buffer_size = 4096
    replay_buffer = (
        torch.rand(buffer_size, 3, 32, 32) * 2 - 1
    )
    start_epoch = 0

    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        replay_buffer = checkpoint["replay_buffer"]
        start_epoch = checkpoint["epoch"]
        print(
            f"Resuming after epoch {start_epoch}",
            flush=True,
        )

    for epoch in range(start_epoch, args.epochs):
        model.train()
        started = time.monotonic()
        total_loss = 0.0
        total_real = 0.0
        total_fake = 0.0
        total_images = 0

        for step, (real_images, _) in enumerate(loader, start=1):
            real_images = real_images.to(device)
            batch_size = real_images.size(0)
            optimizer.zero_grad(set_to_none=True)

            # Select distinct buffer entries for this batch.
            indices = torch.randperm(
                replay_buffer.size(0)
            )[:batch_size]

            initial_images = replay_buffer[indices].to(device)

            fresh_images = (
                torch.rand_like(initial_images) * 2 - 1
            )
            restart = (
                torch.rand(batch_size, 1, 1, 1, device=device)
                < 0.05
            )
            initial_images = torch.where(
                restart,
                fresh_images,
                initial_images,
            )

            # Only image pixels are updated during sampling.
            fake_images = langevin_sample(
                model,
                initial_images,
                **sampling,
            )

            replay_buffer[indices] = fake_images.cpu()

            # Now update network weights using detached samples.
            real_energy = model(real_images)
            fake_energy = model(fake_images.detach())

            contrastive_loss = (
                real_energy.mean() - fake_energy.mean()
            )

            # Keep energy magnitudes from growing without bound.
            regularization = 0.1 * (
                real_energy.square().mean()
                + fake_energy.square().mean()
            )
            loss = contrastive_loss + regularization

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite training loss")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True,
            )
            optimizer.step()

            total_loss += loss.item() * batch_size
            total_real += real_energy.mean().item() * batch_size
            total_fake += fake_energy.mean().item() * batch_size
            total_images += batch_size

            if step == 1 or step % 100 == 0:
                print(
                    f"Epoch {epoch + 1}/{args.epochs} | "
                    f"Batch {step}/{len(loader)} | "
                    f"Loss: {loss.item():.4f} | "
                    f"Real E: {real_energy.mean().item():.3f} | "
                    f"Fake E: {fake_energy.mean().item():.3f}",
                    flush=True,
                )

        cpu_state = {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        }

        torch.save(
            {
                "config": config,
                "sampling": sampling,
                "model": cpu_state,
            },
            weights_path,
        )

        temporary_path = checkpoint_path.with_suffix(".tmp")
        torch.save(
            {
                "epoch": epoch + 1,
                "config": config,
                "sampling": sampling,
                "model": cpu_state,
                "optimizer": optimizer.state_dict(),
                "replay_buffer": replay_buffer,
            },
            temporary_path,
        )
        temporary_path.replace(checkpoint_path)

        elapsed = time.monotonic() - started
        print(
            f"Epoch {epoch + 1} completed | "
            f"Average loss: {total_loss / total_images:.4f} | "
            f"Real E: {total_real / total_images:.3f} | "
            f"Fake E: {total_fake / total_images:.3f} | "
            f"Time: {elapsed:.0f}s | Weights saved",
            flush=True,
        )

    print("Training finished.", flush=True)


if __name__ == "__main__":
    main()