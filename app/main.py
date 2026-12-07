
import io
from pathlib import Path
from fastapi.responses import Response
from torchvision.utils import save_image

from app.gan_model import Generator

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from app.bigram_model import BigramModel
from app.embedding_model import EmbeddingModel
from app.cnn_model import CNNModel
from app.rl_posttraining import generate_formatted_answer, model_source


app = FastAPI()


# 1. Bigram model
corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. "
    "It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective"
]

bigram_model = BigramModel(corpus)


class TextGenerationRequest(BaseModel):
    start_word: str
    length: int


# 2. Embedding model
embedding_model = EmbeddingModel()


class EmbeddingRequest(BaseModel):
    word: str


class ReasoningRequest(BaseModel):
    context: str
    question: str
    max_new_tokens: int = 96


# 3. CNN image classifier
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

BASE_DIR = Path(__file__).resolve().parent.parent

# GAN handwritten digit generator
GAN_MODEL_PATH = BASE_DIR / "gan_generator.pth"

gan_generator = Generator()
gan_generator.load_state_dict(
    torch.load(
        GAN_MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)
gan_generator.eval()

MODEL_PATH = BASE_DIR / "cnn_model.pth"

cnn_model = CNNModel()

cnn_model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)

cnn_model.eval()

image_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])


# 4. API endpoints
@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.post("/generate")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(
        request.start_word,
        request.length
    )
    return {"generated_text": generated_text}


@app.post("/embedding")
def get_embedding(request: EmbeddingRequest):
    embedding = embedding_model.calculate_embedding(
        request.word
    )
    return {
        "word": request.word,
        "embedding": embedding
    }


@app.get("/rl/status")
def rl_status():
    source, status = model_source()
    return {
        "model_source": source,
        "status": status,
        "response_prefix": "That is a great question.",
        "response_suffix": "Let me know if you have any other questions.",
    }


@app.post("/rl/generate")
def generate_reasoning_answer(request: ReasoningRequest):
    if not request.context.strip() or not request.question.strip():
        raise HTTPException(status_code=422, detail="Context and question are required.")
    if not 1 <= request.max_new_tokens <= 256:
        raise HTTPException(
            status_code=422, detail="max_new_tokens must be between 1 and 256."
        )
    try:
        answer, status = generate_formatted_answer(
            request.context, request.question, request.max_new_tokens
        )
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Could not load the configured Hugging Face model: {exc}",
        ) from exc
    return {"answer": answer, "model_status": status}


# Preserve the endpoint name specified by the Module 9 class activity.
@app.post("/generate_with_llm")
def generate_with_llm(request: ReasoningRequest):
    return generate_reasoning_answer(request)


@app.post("/classify-image")
def classify_image(file: UploadFile = File(...)):
    try:
        image_bytes = file.file.read()
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file."
        )

    image_tensor = image_transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = cnn_model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_index = torch.max(
            probabilities, dim=1
        )

    predicted_class = CIFAR10_CLASSES[
        predicted_index.item()
    ]

    return {
        "filename": file.filename,
        "predicted_class": predicted_class,
        "confidence": round(confidence.item(), 4)
    }

@app.get("/generate-digit")
def generate_digit():
    noise = torch.randn(1, 100)

    with torch.inference_mode():
        generated_image = gan_generator(noise)

    # Convert pixels from [-1, 1] to [0, 1].
    generated_image = (generated_image + 1) / 2

    buffer = io.BytesIO()
    save_image(generated_image, buffer, format="PNG")

    return Response(
        content=buffer.getvalue(),
        media_type="image/png"
    )

# Assignment 4: CIFAR-10 image generators
from threading import Lock

from app.diffusion_model import DiffusionModel
from app.energy_model import EnergyModel, langevin_sample


diffusion_saved = torch.load(
    BASE_DIR / "diffusion_model.pth",
    map_location="cpu",
    weights_only=True,
)
diffusion_model = DiffusionModel(**diffusion_saved["config"])
diffusion_model.load_state_dict(diffusion_saved["model"])
diffusion_model.eval()
del diffusion_saved


energy_saved = torch.load(
    BASE_DIR / "energy_model.pth",
    map_location="cpu",
    weights_only=True,
)
energy_model = EnergyModel(**energy_saved["config"])
energy_model.load_state_dict(energy_saved["model"])
energy_model.eval()
energy_sampling = dict(energy_saved["sampling"])
del energy_saved

# Sampling temporarily changes model state.
# Serialize requests to avoid overlapping those changes.
diffusion_lock = Lock()
energy_lock = Lock()


def generated_image_response(images):
    if not torch.isfinite(images).all().item():
        raise HTTPException(
            status_code=500,
            detail="Image generation produced invalid values.",
        )

    buffer = io.BytesIO()
    save_image(
        (images.detach().cpu().clamp(-1, 1) + 1) / 2,
        buffer,
        format="PNG",
    )
    return Response(
        content=buffer.getvalue(),
        media_type="image/png",
    )


@app.get("/generate-diffusion", response_class=Response)
def generate_diffusion():
    with diffusion_lock:
        images = diffusion_model.sample(num_images=1)

    return generated_image_response(images)


@app.get("/generate-energy", response_class=Response)
def generate_energy():
    initial_images = torch.rand(1, 3, 32, 32) * 2 - 1

    with energy_lock:
        images = langevin_sample(
            energy_model,
            initial_images,
            **energy_sampling,
        )

    return generated_image_response(images)
