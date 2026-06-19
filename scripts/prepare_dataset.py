"""
将原始图片按 8:1:1 划分到 train/val/test，并创建 YOLO 目录结构。

用法:
  python scripts/prepare_dataset.py --source ./raw_images

标注文件需与图片同名，放在 raw_labels/ 目录（YOLO txt 格式）。
"""
import argparse
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "dataset" / "goose_duck_legs"
SPLITS = ("train", "val", "test")


def copy_pair(image: Path, label: Path | None, split: str) -> None:
    img_dst = DATASET_ROOT / "images" / split / image.name
    lbl_dst = DATASET_ROOT / "labels" / split / f"{image.stem}.txt"
    shutil.copy2(image, img_dst)
    if label and label.exists():
        shutil.copy2(label, lbl_dst)
    else:
        lbl_dst.write_text("", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="准备 YOLO 数据集目录")
    parser.add_argument("--source", type=Path, required=True, help="原始图片目录")
    parser.add_argument("--labels", type=Path, default=None, help="标注 txt 目录，默认 source 同级 raw_labels")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source: Path = args.source.resolve()
    labels_dir: Path = (args.labels or source.parent / "raw_labels").resolve()

    if not source.is_dir():
        raise FileNotFoundError(f"图片目录不存在: {source}")

    images = sorted(
        p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    )
    if not images:
        raise ValueError(f"未在 {source} 找到图片")

    random.seed(args.seed)
    random.shuffle(images)

    n = len(images)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    split_map = {
        "train": images[:n_train],
        "val": images[n_train : n_train + n_val],
        "test": images[n_train + n_val :],
    }

    for split in SPLITS:
        (DATASET_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

    for split, items in split_map.items():
        for img in items:
            lbl = labels_dir / f"{img.stem}.txt"
            copy_pair(img, lbl, split)

    print(f"完成: train={len(split_map['train'])}, val={len(split_map['val'])}, test={len(split_map['test'])}")
    print(f"数据集目录: {DATASET_ROOT}")


if __name__ == "__main__":
    main()
