from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x_min: float = Field(description="Left edge in pixels")
    y_min: float = Field(description="Top edge in pixels")
    x_max: float = Field(description="Right edge in pixels")
    y_max: float = Field(description="Bottom edge in pixels")


class Detection(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1)
    bounding_box: BoundingBox


class DetectionResponse(BaseModel):
    image_width: int
    image_height: int
    detections: list[Detection]
