import io

from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image

from app.config import settings
from app.schemas.detection import DetectResponse, HealthResponse
from app.services.detector import detector

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_path=detector.model_path,
        model_loaded=detector.is_loaded,
    )


@router.post("/detect", response_model=DetectResponse)
async def detect_image(file: UploadFile = File(...)) -> DetectResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传图片文件（jpg/png/webp 等）")

    content = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(status_code=400, detail=f"图片大小不能超过 {settings.max_upload_mb}MB")

    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="无法解析图片文件") from exc

    detections, annotated_base64 = detector.predict(image)
    return DetectResponse(
        image_width=image.width,
        image_height=image.height,
        detections=detections,
        annotated_image_base64=annotated_base64,
    )
