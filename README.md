# SPS Generative AI - Assignment 1

This project implements a FastAPI application with bigram text generation and spaCy word embeddings.

## Features

- Bigram text generation
- Word embeddings using spaCy `en_core_web_lg`
- FastAPI endpoints for model inference
- Docker deployment

## Run with Docker

Build the Docker image:

```bash
docker build -t sps-genai .
```

Run the container:

```bash
docker run -p 8000:80 sps-genai
```

Open the FastAPI documentation in a browser:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

### POST /generate

Example request:

```json
{
  "start_word": "the",
  "length": 10
}
```

### POST /embedding

Example request:

```json
{
  "word": "apple"
}
```

The `/embedding` endpoint returns the input word and its embedding vector generated using spaCy `en_core_web_lg`.

## Assignment 3: GAN Image Generation

### Architecture

The GAN is implemented in PyTorch.

- Generator: 100-dimensional noise → Linear (7×7×128) → reshape
  → ConvTranspose2d (128→64, kernel 4, stride 2, padding 1)
  → BatchNorm2d → ReLU
  → ConvTranspose2d (64→1, kernel 4, stride 2, padding 1)
  → Tanh.
- Discriminator: Conv2d (1→64, kernel 4, stride 2, padding 1)
  → LeakyReLU(0.2)
  → Conv2d (64→128, kernel 4, stride 2, padding 1)
  → BatchNorm2d → LeakyReLU(0.2)
  → Flatten → Linear → Sigmoid.

### Training

The model was trained on the MNIST training set for 20 epochs,
using a batch size of 128, binary cross-entropy loss, and Adam
optimizers with learning rate 0.0002 and betas (0.5, 0.999).
Images are normalized to [-1, 1] to match the generator's Tanh output.

Run training from the project root:

```bash
python -m app.train_gan
```

Training saves generator weights to `gan_generator.pth` and
sample grids to `gan_samples/`.

### Generated Samples

![Generated MNIST digits after 20 epochs](gan_samples/epoch_20.png)

The generated samples show varied digit shapes, although some
digits remain distorted. This is an unconditional GAN, so the
generated digit cannot be selected by label.

### API

`GET /generate-digit` returns a randomly generated 28×28 digit
as a PNG image.

Run locally:

```bash
python -m uvicorn app.main:app --reload --port 8000
```

### Docker

```bash
docker build -t sps-genai .
docker run --rm -p 127.0.0.1:8000:80 sps-genai
```

Open http://127.0.0.1:8000/generate-digit to generate an image.

### Validation

- Generator and discriminator output shapes checked.
- MNIST training completed for 20 epochs.
- Local API successfully returned generated PNG images.
- Docker image built and the container API successfully returned
  a generated image.

## Assignment 4: Diffusion and Energy-Based Image Generation

Both models use the CIFAR-10 training set: 32x32 RGB images
normalized to [-1, 1].

### Diffusion model

A time-conditioned UNet predicts added Gaussian noise using
mean squared error loss. Training completed for 20 epochs
with batch size 64. Generation uses 1000 reverse diffusion steps.

Train:

    python -m app.train_diffusion --epochs 20 --batch-size 64

Resume to a total of 20 epochs:

    python -m app.train_diffusion --epochs 20 --batch-size 64 --resume

![Diffusion samples](diffusion_samples/epoch_20.png)

### Energy-based model

A convolutional network assigns one scalar energy per image.
Training minimizes real-image energy minus sampled-image energy,
plus squared-energy regularization. A replay buffer reuses samples,
with 5% random restarts.

Training completed for 5 epochs with batch size 64.
Langevin sampling updates image pixels with network weights fixed.
Training and the API use 60 steps, step size 10.0,
and noise standard deviation 0.005.

Train:

    python -m app.train_energy --epochs 5 --batch-size 64

Resume to a total of 5 epochs:

    python -m app.train_energy --epochs 5 --batch-size 64 --resume

![Energy sampling comparison](energy_samples/epoch_05_comparison.png)

Rows show initial noise, 60-step samples, and 600-step samples.

### API endpoints

- GET /generate-diffusion returns a 32x32 RGB PNG.
- GET /generate-energy returns a 32x32 RGB PNG.

Both endpoints load trained weights and run on CPU.
Diffusion generation may take some time.

### Docker deployment

Build:

    docker build -t sps-genai-a4 .

Run:

    docker run --rm -p 127.0.0.1:8001:80 sps-genai-a4

Open:

- http://127.0.0.1:8001/docs
- http://127.0.0.1:8001/generate-diffusion
- http://127.0.0.1:8001/generate-energy

The image includes diffusion_model.pth and energy_model.pth.
Training datasets and resume checkpoints are not required at runtime.

### Validation and limitations

Both endpoints returned images locally and HTTP 200 responses
from the Docker container on the development Mac.

Diffusion samples show coarse colors and shapes but remain distorted.
Energy samples remain dominated by noise and textures.
Lower energy alone does not demonstrate recognizable image quality.
Deployment on the instructor's machine has not been verified.
