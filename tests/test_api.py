from io import BytesIO
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import BoundingBox, Detection


class FakeDetector:
    def detect(self, image: np.ndarray) -> list[Detection]:
        return [
            Detection(
                label="person",
                confidence=0.91,
                bounding_box=BoundingBox(x_min=1, y_min=2, x_max=20, y_max=30),
            )
        ]


class FailingDetector:
    def detect(self, image: np.ndarray) -> list[Detection]:
        raise RuntimeError("Model is unable to process")


def encoded_png() -> bytes:
    image = np.zeros((32, 48, 3), dtype=np.uint8)
    success, buffer = cv2.imencode(".png", image)
    assert success
    return buffer.tobytes()


def test_detect_returns_object_names_and_boxes() -> None:
    with patch("app.main.ObjectDetector", return_value=FakeDetector()):
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/detect",
                files={"file": ("sample.png", BytesIO(encoded_png()), "image/png")},
            )

    assert response.status_code == 200
    payload = response.json()
    assert payload["image_width"] == 48
    assert payload["image_height"] == 32
    assert payload["detections"][0]["label"] == "person"
    assert payload["detections"][0]["confidence"] == 0.91
    assert payload["detections"][0]["bounding_box"]["x_min"] == 1


def test_rejects_non_image_upload() -> None:
    with patch("app.main.ObjectDetector", return_value=FakeDetector()):
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/detect",
                files={"file": ("not-image.txt", b"hello", "text/plain")},
            )

    assert response.status_code == 415


def test_detect_reports_model_failure() -> None:
    with patch("app.main.ObjectDetector", return_value=FailingDetector()):
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/detect",
                files={"file": ("sample.png", BytesIO(encoded_png()), "image/png")},
            )

    assert response.status_code == 500
    assert response.json() == {"detail": "Object detection failed."}


def test_health_reports_model_state() -> None:
    with patch("app.main.ObjectDetector", return_value=FakeDetector()):
        with TestClient(app) as client:
            response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}
