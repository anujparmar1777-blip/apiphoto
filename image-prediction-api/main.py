"""
Image Prediction API
=====================
A FastAPI service that accepts an uploaded image and returns the model's
top-K predicted class labels with confidence scores.

Model: ResNet18 pretrained on ImageNet (torchvision).
Swap `MODEL_NAME` / `load_model()` to use a different architecture or your
own fine-tuned weights.
"""

import io
import time
import logging
from typing import List

import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
MODEL_NAME = "resnet18"
MAX_FILE_SIZE_MB = 10
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
DEFAULT_TOP_K = 5

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("image-prediction-api")

# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
app = FastAPI(
    title="Image Prediction API",
    description="Upload an image and get back the top predicted classes.",
    version="1.0.0",
)

# Allow browser-based clients to call this API. Tighten in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------------------------------
# Model loading (done once at startup, not per-request)
# --------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
class_labels: List[str] = []

preprocess = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def load_model():
    """Load pretrained ResNet18 + ImageNet class labels."""
    global model, class_labels

    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.eval()
    model.to(device)

    class_labels = weights.meta["categories"]
    logger.info(f"Loaded {MODEL_NAME} with {len(class_labels)} classes on {device}")


@app.on_event("startup")
def startup_event():
    load_model()


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
class Prediction(BaseModel):
    label: str
    confidence: float


class PredictionResponse(BaseModel):
    predictions: List[Prediction]
    model: str
    inference_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model_loaded=model is not None,
        device=str(device),
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(..., description="Image file to classify"),
    top_k: int = Query(DEFAULT_TOP_K, ge=1, le=20, description="Number of top predictions to return"),
):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet")

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported content type '{file.content_type}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_CONTENT_TYPES))}",
        )

    raw_bytes = await file.read()
    size_mb = len(raw_bytes) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f} MB). Max is {MAX_FILE_SIZE_MB} MB.",
        )

    try:
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the uploaded file as an image")

    start = time.perf_counter()
    input_tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1)[0]

    top_probs, top_idxs = torch.topk(probs, k=top_k)
    elapsed_ms = (time.perf_counter() - start) * 1000

    predictions = [
        Prediction(label=class_labels[idx], confidence=round(prob.item(), 4))
        for prob, idx in zip(top_probs, top_idxs)
    ]

    return PredictionResponse(
        predictions=predictions,
        model=MODEL_NAME,
        inference_time_ms=round(elapsed_ms, 2),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
