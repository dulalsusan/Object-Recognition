import logging
from typing import Any

import numpy as np
from ultralytics import YOLO

from app.schemas import BoundingBox, Detection

logger = logging.getLogger(__name__)


class ObjectDetector:
    """Thin wrapper around an Ultralytics YOLO model."""

    def __init__(self, model_path: str, confidence_threshold: float) -> None:
        try:
            self.model = YOLO(model_path)
        except Exception as exc:
            logger.exception("Could not load YOLO model %s", model_path)
            raise RuntimeError(
                f"Could not load model '{model_path}'. Check the model path and network access."
            ) from exc
        self.confidence_threshold = confidence_threshold

    def detect(self, image: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            source=image,
            conf=self.confidence_threshold,
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            boxes: Any = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls[0].item())
                label = result.names.get(class_id, str(class_id))
                x_min, y_min, x_max, y_max = (
                    float(value) for value in box.xyxy[0].tolist()
                )
                detections.append(
                    Detection(
                        label=label,
                        confidence=float(box.conf[0].item()),
                        bounding_box=BoundingBox(
                            x_min=x_min,
                            y_min=y_min,
                            x_max=x_max,
                            y_max=y_max,
                        ),
                    )
                )
        return detections
