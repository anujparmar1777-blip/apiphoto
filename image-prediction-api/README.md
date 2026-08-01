# Image Prediction API

A REST API that classifies images using a pretrained ResNet18 model (ImageNet, 1000 classes).

## Endpoints

| Method | Path       | Description                                  |
|--------|------------|-----------------------------------------------|
| GET    | `/health`  | Health check + model/device status            |
| POST   | `/predict` | Upload an image, get top-K predicted classes  |
| GET    | `/docs`    | Interactive Swagger UI (auto-generated)        |

### `POST /predict`

**Form data:** `file` — image file (jpeg, png, webp, bmp; max 10 MB)
**Query param:** `top_k` (optional, default 5, range 1–20)

**Example response:**
```json
{
  "predictions": [
    {"label": "golden_retriever", "confidence": 0.9123},
    {"label": "Labrador_retriever", "confidence": 0.0421},
    {"label": "cocker_spaniel", "confidence": 0.0089}
  ],
  "model": "resnet18",
  "inference_time_ms": 42.7
}
```

## Setup

```bash
pip install -r requirements.txt
python main.py
```

The API will be live at `http://localhost:8000`. First startup downloads the pretrained
weights (~45 MB), which requires internet access to `download.pytorch.org`.

Interactive docs: `http://localhost:8000/docs`

## Try it

```bash
curl -X POST "http://localhost:8000/predict?top_k=3" \
  -F "file=@your_image.jpg"
```

Or use the included test client:
```bash
python test_client.py your_image.jpg
```

## Docker

```bash
docker build -t image-prediction-api .
docker run -p 8000:8000 image-prediction-api
```

## Customizing the model

To use your own fine-tuned model instead of the default ImageNet ResNet18, edit
`load_model()` in `main.py`:

```python
def load_model():
    global model, class_labels
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, NUM_YOUR_CLASSES)
    model.load_state_dict(torch.load("your_weights.pth", map_location=device))
    model.eval().to(device)
    class_labels = ["your", "class", "names", ...]
```

## Production notes

- Restrict `allow_origins` in the CORS middleware to your actual frontend domain.
- Put this behind a process manager (e.g. `gunicorn -k uvicorn.workers.UvicornWorker`) with multiple workers for concurrent load.
- Add authentication (API key / OAuth) before exposing publicly.
- Consider a request queue or batching if you expect high throughput, since inference is currently synchronous per-request.
