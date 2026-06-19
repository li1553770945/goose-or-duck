import base64
import io
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

from app.config import settings
from app.schemas.detection import BoundingBox, Detection


class YoloDetector:
    def __init__(self) -> None:
        self._model: YOLO | None = None
        self._model_path: str | None = None

    def load(self, model_path: str | None = None) -> None:
        path = model_path or settings.model_path
        resolved = self._resolve_model_path(path)
        if self._model is not None and self._model_path == str(resolved):
            return
        self._model = YOLO(str(resolved))
        self._model_path = str(resolved)

    @staticmethod
    def _resolve_model_path(path: str) -> Path:
        candidate = Path(path)
        if candidate.is_file():
            return candidate
        project_candidate = settings.project_root / path
        if project_candidate.is_file():
            return project_candidate
        return candidate

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_path(self) -> str:
        return self._model_path or settings.model_path

    def predict(self, image: Image.Image, return_annotated: bool = True) -> tuple[list[Detection], str | None]:
        if self._model is None:
            self.load()

        assert self._model is not None
        results = self._model.predict(
            source=image,
            conf=settings.conf_threshold,
            iou=settings.iou_threshold,
            verbose=False,
        )
        result = results[0]
        names = result.names or {}
        detections: list[Detection] = []

        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=str(names.get(cls_id, f"class_{cls_id}")),
                        confidence=conf,
                        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    )
                )

        annotated_base64: str | None = None
        if return_annotated:
            plotted = result.plot()
            plotted_image = Image.fromarray(plotted[..., ::-1])
            buffer = io.BytesIO()
            plotted_image.save(buffer, format="JPEG", quality=90)
            annotated_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        return detections, annotated_base64


detector = YoloDetector()
