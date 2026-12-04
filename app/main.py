import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from app.config import get_settings
from app.detector import ObjectDetector
from app.schemas import DetectionResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    application.state.detector = ObjectDetector(
        model_path=settings.model_path,
        confidence_threshold=settings.confidence_threshold,
    )
    yield
    application.state.detector = None


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health(request: Request) -> dict[str, str | bool]:
    return {
        "status": "ok",
        "model_loaded": getattr(request.app.state, "detector", None) is not None,
    }


@app.post("/api/v1/detect", response_model=DetectionResponse)
async def detect_objects(
    request: Request,
    file: UploadFile = File(..., description="Image to analyze"),
) -> DetectionResponse:
    max_bytes = settings.max_upload_size_bytes
    try:
        contents = await file.read(max_bytes + 1)
    finally:
        await file.close()

    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds the {settings.max_upload_size_mb} MB upload limit.",
        )

    encoded_image = np.frombuffer(contents, dtype=np.uint8)
    image = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(
            status_code=415,
            detail="Uploaded file is not a supported or valid image.",
        )

    image_height, image_width = image.shape[:2]
    if image_width * image_height > settings.max_image_pixels:
        raise HTTPException(status_code=413, detail="Image dimensions are too large.")

    detector = getattr(request.app.state, "detector", None)
    if detector is None:
        raise HTTPException(status_code=503, detail="The recognition model is unavailable.")

    try:
        detections = await run_in_threadpool(detector.detect, image)
    except Exception as exc:
        logger.exception("Object detection failed")
        raise HTTPException(status_code=500, detail="Object detection failed.") from exc

    return DetectionResponse(
        image_width=image_width,
        image_height=image_height,
        detections=detections,
    )
