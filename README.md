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

## Assignment 5: From Generation to Reasoning

### Instructor code followed

- **Module 9** uses Hugging Face `AutoModelForCausalLM` with
  `openai-community/gpt2`, fine-tuned on SQuAD. Its QA prompt is
  `Context: ...\nQuestion: ...\nAnswer:`. This project expects the resulting
  class-activity checkpoint at `checkpoints/gpt2-squad`.
- **Module 11** demonstrates REINFORCE: sample actions from the current policy,
  score the episode, then update parameters with a policy-gradient loss. The
  assignment applies that same update to the Module 9 GPT-2 completion tokens;
  it does not replace GPT-2 with Module 11's small toy feed-forward network.

### RL post-training

Run the GPT-2 full fine-tuning section from Module 9 Practical 2. The provided
script follows the instructor notebook's GPT-2 architecture, SQuAD prompt and
answer-only labels, and `QUICK_RUN=True` settings (200 examples, one epoch).
It saves the checkpoint to the same `gpt2-squad/` project-root location as the
instructor notebook. Install the training dependencies and run:

```bash
uv sync --no-frozen --group training
uv run python -m app.train_module9_gpt2_sft
```

When that completes, run Assignment 5's REINFORCE training:

```bash
uv run python -m app.train_rl_posttrain --steps 100
```

The script samples answers from four short factual QA prompts. Its terminal
reward is based on overlap with the known answer tokens, and REINFORCE updates
the sampled answer-token log-probabilities. The API keeps the Module 9 QA
prompt template and wraps the model's answer with a consistent opening and
closing phrase. The script saves model and tokenizer files to
`checkpoints/gpt2-rl-format/`. Model weights are excluded from Git because the
Module 9 checkpoint is roughly 500 MB and the RL checkpoint is similarly large.
The printed reward summary covers training samples only, not a held-out quality
evaluation. A local generation check found repeated prompt text in some answers,
so describe this as an experimental policy rather than a reliably improved QA
model.

For a base GPT-2 code demonstration only, the trainer accepts
`--model-path openai-community/gpt2`; that option does not use the Module 9
SQuAD-finetuned model.

### FastAPI inference and Docker

- `GET /rl/status` reports which checkpoint the service will load.
- `POST /generate_with_llm` (Module 9 endpoint name) and `POST /rl/generate`
  accept `context`, `question`, and optional
  `max_new_tokens` (1–256), then returns a generated answer.

The API prefers `checkpoints/gpt2-rl-format`, then the Module 9 `gpt2-squad`,
then the Hugging Face base GPT-2 model. The final fallback is clearly marked
`base_model_fallback` in status and response metadata; it is not the RL policy.
To use your trained policy in Docker, mount the generated checkpoint:

```bash
docker build -t sps-genai-a5 .
docker run --rm -p 127.0.0.1:8000:80 \
  -v "$PWD/checkpoints/gpt2-rl-format:/models/gpt2-rl-format:ro" \
  -e RL_MODEL_PATH=/models/gpt2-rl-format sps-genai-a5
```

Then open `http://127.0.0.1:8000/docs` and call `POST /rl/generate` with:

```json
{
  "context": "A triangle has three sides.",
  "question": "How many sides does a triangle have?",
  "max_new_tokens": 64
}
```

The Docker build does not bundle the large Hugging Face checkpoint. For the
fallback model, the container needs Hugging Face Hub network access the first
time it loads GPT-2.

### Assignment 5 theory answers

#### Question 1: State values

With vocabulary `{I, like, pizza}`, there are `3^k` distinct length-`k`
sequences.

1. **One-word states:** `[I]`, `[like]`, `[pizza]`.
   **Two-word states:** `[I,I]`, `[I,like]`, `[I,pizza]`, `[like,I]`,
   `[like,like]`, `[like,pizza]`, `[pizza,I]`, `[pizza,like]`, `[pizza,pizza]`.
2. There are `3^3 = 27` terminal three-word states; exactly one,
   `[I,like,pizza]`, receives reward `+10`.
3. Under a uniform policy and `gamma = 1`,
   `V(s) = 10 × P(reach [I,like,pizza] | s)`:
   - `V([]) = 10 × (1/3)^3 = 10/27 ≈ 0.3704`.
   - `V([I]) = 10 × (1/3)^2 = 10/9 ≈ 1.1111`.
   - `V([I,like]) = 10 × (1/3) = 10/3 ≈ 3.3333`.
   - `V([I,pizza]) = 0`, since the remaining one word cannot produce the target.

#### Question 2: Q-learning update

The update rule is

`Q(s,a) ← Q(s,a) + α [r + γ max_a′ Q(s′,a′) − Q(s,a)]`.

For `s=[I]`, `a=like`, `s′=[I,like]`, `r=0`, `α=0.5`, `γ=1`,
`Q(s,a)=1.0`, and `max_a′ Q(s′,a′)=2.0`:

`Q_new([I], like) = 1.0 + 0.5 × (0 + 1 × 2.0 − 1.0) = 1.5`.
