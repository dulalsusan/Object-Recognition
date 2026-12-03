# Image Object Recognition API

A FastAPI service that accepts an image upload and returns object labels, confidence scores, and bounding boxes using a pretrained Ultralytics YOLO model. OpenCV decodes and validates the uploaded image.

## Requirements

- Python 3.10 or newer
- pip
- Network access on the first run if the configured model weights are not present locally

## Run locally

From the project directory, create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload
```

The API is available at `http://127.0.0.1:8000`. On first startup, Ultralytics downloads `yolov8n.pt` unless that weight file is already available. You can point `MODEL_PATH` at another compatible model through `.env`.

Interactive API documentation: `http://127.0.0.1:8000/docs`.

## API

### `POST /api/v1/detect`

Send a multipart form upload using the field name `file`:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/detect" -F "file=@photo.jpg"
```

Example response:

```json
{
  "image_width": 1280,
  "image_height": 720,
  "detections": [
    {
      "label": "person",
      "confidence": 0.94,
      "bounding_box": {
        "x_min": 145.2,
        "y_min": 62.8,
        "x_max": 590.1,
        "y_max": 701.4
      }
    }
  ]
}
```

Bounding-box coordinates are pixel positions in the uploaded image. `detections` is an empty array when nothing is recognized.

Possible errors include `400` for an empty upload, `413` for an oversized upload/image, `415` for invalid image data, `503` if the model is unavailable, and `500` if inference fails.

### `GET /health`

Returns service health and whether the model loaded, for example:

```json
{"status":"ok","model_loaded":true}
```

## Configuration

Copy `.env.example` to `.env` and set any of the following:

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_PATH` | `yolov8n.pt` | Ultralytics model path/name |
| `CONFIDENCE_THRESHOLD` | `0.25` | Minimum detection confidence from 0 to 1 |
| `MAX_UPLOAD_SIZE_MB` | `10` | Maximum upload size |
| `MAX_IMAGE_PIXELS` | `25000000` | Maximum decoded image area |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins, or `*`; credentials remain disabled |

## Run tests

```powershell
python -m pytest
```

Tests use a mocked detector and do not download YOLO weights.

## Docker

Build and run the API:

```powershell
docker build -t object-recognition-api .
docker run --rm -p 8000:8000 object-recognition-api
```

The model is downloaded when the container starts for the first time unless a model is mounted/configured separately. For production, consider mounting a persistent model cache and setting `MODEL_PATH` explicitly.
