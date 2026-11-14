import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from app.diffusion_model import DiffusionModel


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

    config = {
        "timesteps": 1000,
        "base_channels": 32,
        "time_dim": 128,
    }

    checkpoint_path = BASE_DIR / "diffusion_checkpoint.pth"
    weights_path = BASE_DIR / "diffusion_model.pth"
    checkpoint = None

    if args.resume:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        config = checkpoint["config"]

    model = DiffusionModel(**config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0002,
    )

    start_epoch = 0

    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"]
        print(
            f"Resuming after epoch {start_epoch}",
            flush=True,
        )

    for epoch in range(start_epoch, args.epochs):
        model.train()
        started = time.monotonic()
        total_loss = 0.0
        total_images = 0

        for step, (images, _) in enumerate(loader, start=1):
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)

            loss = model.training_loss(images)

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite training loss")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True,
            )
            optimizer.step()

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_images += batch_size

            if step == 1 or step % 100 == 0:
                print(
                    f"Epoch {epoch + 1}/{args.epochs} | "
                    f"Batch {step}/{len(loader)} | "
                    f"Loss: {loss.item():.4f}",
                    flush=True,
                )

        # Save CPU weights so inference can run on other machines.
        cpu_state = {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        }

        torch.save(
            {
                "config": config,
                "model": cpu_state,
            },
            weights_path,
        )

        # Save optimizer state as well for resuming training.
        temporary_path = checkpoint_path.with_suffix(".tmp")
        torch.save(
            {
                "epoch": epoch + 1,
                "config": config,
                "model": cpu_state,
                "optimizer": optimizer.state_dict(),
            },
            temporary_path,
        )
        temporary_path.replace(checkpoint_path)

        elapsed = time.monotonic() - started
        print(
            f"Epoch {epoch + 1} completed | "
            f"Average loss: {total_loss / total_images:.4f} | "
            f"Time: {elapsed:.0f}s | Weights saved",
            flush=True,
        )

    print("Training finished.", flush=True)


if __name__ == "__main__":
    main()