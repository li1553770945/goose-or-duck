"""
训练鹅腿/鸭腿检测模型。

用法:
  cd backend && python ../scripts/train.py

首次运行会自动下载 YOLO26 预训练权重。
"""
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "dataset" / "goose_duck_legs" / "data.yaml"


def main() -> None:
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"数据集配置不存在: {DATA_YAML}")

    # YOLO26 预训练模型，可选 n/s/m/l/x
    model = YOLO("yolo26n.pt")

    model.train(
        data=str(DATA_YAML),
        epochs=100,
        imgsz=640,
        batch=16,
        patience=20,
        project=str(ROOT / "runs" / "detect"),
        name="goose_duck_legs",
        exist_ok=True,
        pretrained=True,
        device=0,  # 无 GPU 时改为 "cpu"
    )


if __name__ == "__main__":
    main()
