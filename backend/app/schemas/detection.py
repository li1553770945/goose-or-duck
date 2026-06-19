from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox


class DetectResponse(BaseModel):
    image_width: int
    image_height: int
    detections: list[Detection]
    annotated_image_base64: str | None = None


class HealthResponse(BaseModel):
    status: str
    model_path: str
    model_loaded: bool
