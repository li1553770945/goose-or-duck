# 鹅腿鸭腿鉴别器

基于 **Ultralytics YOLO26** + **FastAPI** + **Vue 3 / Vite** 的目标检测 Web 应用。  
用于识别熟食照片中的 **鹅腿（goose_leg）** 与 **鸭腿（duck_leg）**。

> 参考文档：[Ultralytics 中文文档](https://docs.ultralytics.com/zh)

---

## 项目结构

```
goose-goose-duck/
├── backend/          # FastAPI 推理服务
├── frontend/         # Vue + Vite 前端
├── dataset/          # YOLO 数据集配置与目录
├── scripts/          # 数据准备 & 训练脚本
└── runs/             # 训练输出（自动生成）
```

---

## 快速启动

### 1. 后端

```bash
cd backend
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
copy .env.example .env

# 启动 API（默认 http://127.0.0.1:8000）
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

首次启动会自动下载 `yolo26n.pt` 预训练权重（仅作演示，**不能**直接区分鹅腿鸭腿）。

### 2. 前端

```bash
cd frontend
yarn
yarn dev
```

浏览器打开 http://localhost:5173 ，上传图片即可调用 `/api/detect`。

### 3. 使用自训练模型

训练完成后，修改 `backend/.env`：

```env
MODEL_PATH=../runs/detect/goose_duck_legs/weights/best.pt
```

重启后端即可。

---

## 一、如何搜索 / 收集数据

目标：每类至少 **200～500 张** 清晰照片，场景尽量多样（食堂、外卖、街边摊、超市熟食区等）。

### 推荐关键词

| 类别 | 中文搜索词 | 英文（可选） |
|------|-----------|-------------|
| 鹅腿 | 鹅腿、烧鹅腿、卤鹅腿、北大鹅腿 | goose leg, roasted goose leg |
| 鸭腿 | 鸭腿、烤鸭腿、卤鸭腿、鸭腿饭 | duck leg, roasted duck leg |

### 数据来源建议

1. **自己拍摄**（最可靠）：实地购买标注清楚的鹅腿/鸭腿，多角度、多光照拍摄。
2. **电商平台**：商品详情页通常标明「鹅腿」或「鸭腿」，注意版权，建议仅个人学习使用。
3. **新闻 / 社交媒体**：围绕「鹅腿鸭腿」事件的讨论帖、测评视频中截取清晰帧（需人工核对类别）。
4. **视频抽帧**：
   ```bash
   # 需安装 ffmpeg
   ffmpeg -i video.mp4 -vf fps=1 frames/frame_%04d.jpg
   ```
5. **数据增强**：训练时 YOLO 会自动做 Mosaic、翻转等增强，但**不能替代**真实多样性。

### 数据质量要求

- 主体（腿）占画面一定比例，不要太小。
- 尽量包含完整腿或主要可辨识部位。
- 删除模糊、严重遮挡、无法判断类别的图片。
- 鹅腿与鸭腿数量尽量均衡，避免模型偏向多数类。

将原始图片放入项目根目录的 `raw_images/`。

---

## 二、如何标注数据

YOLO 检测使用 **YOLO 格式** 标注：每张图对应一个同名 `.txt` 文件。

### 标注格式（每行一个目标）

```
<class_id> <x_center> <y_center> <width> <height>
```

- 坐标均为 **相对值**（0～1），相对于图片宽高。
- 本项目类别 ID：
  - `0` → `goose_leg`（鹅腿）
  - `1` → `duck_leg`（鸭腿）

示例（一张图里有一个鹅腿）：

```
0 0.52 0.48 0.35 0.60
```

### 推荐标注工具

| 工具 | 说明 |
|------|------|
| [LabelImg](https://github.com/heartexlabs/labelImg) | 经典桌面工具，导出 YOLO 格式 |
| [CVAT](https://www.cvat.ai/) | 功能强大，适合团队协作 |
| [Roboflow](https://roboflow.com/) | 在线标注 + 自动划分数据集 + 导出 YOLO |
| [makesense.ai](https://www.makesense.ai/) | 浏览器内免费标注 |

**LabelImg 设置**：`PascalVOC` 改为 `YOLO`，`Save` 格式选 YOLO。

标注完成后，将所有 `.txt` 放入 `raw_labels/`（与 `raw_images/` 中图片文件名一一对应）。

### 划分训练集

```bash
python scripts/prepare_dataset.py --source ./raw_images --labels ./raw_labels
```

脚本会按 8:1:1 自动划分到：

```
dataset/goose_duck_legs/
├── images/{train,val,test}/
└── labels/{train,val,test}/
```

---

## 三、如何训练模型

### 环境

在 `backend` 虚拟环境中已安装 `ultralytics`。有 NVIDIA GPU 时训练更快；无 GPU 将 `scripts/train.py` 中 `device=0` 改为 `device="cpu"`。

### 开始训练

```bash
cd backend
.venv\Scripts\Activate.ps1
python ../scripts/train.py
```

或直接使用 CLI（[训练文档](https://docs.ultralytics.com/zh/modes/train/)）：

```bash
yolo detect train data=../dataset/goose_duck_legs/data.yaml model=yolo26n.pt epochs=100 imgsz=640
```

### 模型尺寸选择

| 模型 | 速度 | 精度 | 适用场景 |
|------|------|------|---------|
| yolo26n | 最快 | 较低 | 快速验证、边缘设备 |
| yolo26s | 快 | 中等 | 平衡之选 |
| yolo26m/l/x | 慢 | 高 | 追求准确率 |

### 训练完成后

- 最佳权重：`runs/detect/goose_duck_legs/weights/best.pt`
- 更新 `backend/.env` 中的 `MODEL_PATH`
- 重启后端，刷新前端页面测试

### 验证与预测

```bash
# 在验证集上评估
yolo detect val data=../dataset/goose_duck_legs/data.yaml model=../runs/detect/goose_duck_legs/weights/best.pt

# 对单张图预测
yolo detect predict model=../runs/detect/goose_duck_legs/weights/best.pt source=test.jpg save=True
```

---

## API 说明

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 服务与模型状态 |
| POST | `/api/detect` | 上传图片，返回检测框与标注图（base64） |

交互式文档：http://127.0.0.1:8000/docs

---

## 常见问题

**Q: 为什么现在识别不准？**  
A: 默认 `yolo26n.pt` 是 COCO 等通用数据集预训练模型，不包含鹅腿/鸭腿类别。必须完成自定义数据训练。

**Q: 需要多少数据？**  
A: 每类 200 张通常可见效果；500+ 张、场景多样时更稳定。

**Q: 一张图多个腿怎么标？**  
A: 每个腿单独一行，类别 ID 按实际种类填写。

**Q: AGPL 许可？**  
A: Ultralytics YOLO 开源版为 AGPL-3.0。商业产品需考虑[企业许可](https://docs.ultralytics.com/zh)。

---

## 技术栈

- 检测：[Ultralytics YOLO26](https://docs.ultralytics.com/zh)
- 后端：FastAPI + Uvicorn
- 前端：Vue 3 + TypeScript + Vite + Yarn
