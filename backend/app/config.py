from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # 默认使用 YOLO26；训练完成后替换为 runs/detect/train/weights/best.pt
    model_path: str = "yolo26n.pt"
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_upload_mb: int = 10
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[2]


settings = Settings()
