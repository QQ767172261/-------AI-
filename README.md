1![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1e21098a75d24f5380da56af6d1e6e26.png)

重型机械及人员检测数据集yolo和voc两种标注方式

标签数：4972
框数: 9631

含13个类别以及框数：
mobile_crane (589), tower_crane (235), wheel_loader (921), concrete_mixer_truck (426), backhoe_loader (692), excavator (1350), person (1270), helmet (374), dozer (536), dump_truck (1808), grader (639), compactor (583), vest (208)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/20fd34af6fe54181818652480d9de548.png)


智慧工地移动设备及人员检测**重型机械及人员检测数据集**

| 项目 | 内容 |
|------|------|
| **数据集名称** | 重型机械及人员检测数据集 |
| **总图像数量** | 4,972 张 |
| **总标注框数** | 9,631 个 |
| **类别数量** | 13 类 |
| **标注格式** | 双格式支持：<br>• YOLO 格式（`.txt`）<br>• VOC 格式（`.xml`） |
| **应用场景** | 智慧工地、施工安全监控、人机协同分析、AI视觉算法训练 |

-![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cde6df2cf91545378dfb0274891b5a31.png)


### 📊 类别分布详情

| 类别（英文） | 中文名称 | 标注框数 |
|--------------|----------|----------|
| `mobile_crane`         | 移动式起重机     | 589  |
| `tower_crane`          | 塔式起重机       | 235  |
| `wheel_loader`         | 轮式装载机       | 921  |
| `concrete_mixer_truck` | 混凝土搅拌车     | 426  |
| `backhoe_loader`       | 挖掘装载机       | 692  |
| `excavator`            | 挖掘机           | 1,350 |
| `person`               | 人员             | 1,270 |
| `helmet`               | 安全帽           | 374  |
| `dozer`                | 推土机           | 536  |
| `dump_truck`           | 自卸卡车         | 1,808 |
| `grader`               | 平地机           | 639  |
| `compactor`            | 压路机           | 583  |
| `vest`                 | 反光背心         | 208  |
| **总计**               | —                | **9,631** |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3e4b271b2ff541fbbb7a2f8eab3495fd.png)

### 🔍 数据集特点

- **覆盖全面**：包含主流工程机械类型及关键安全装备（安全帽、反光背心）。
- **人机共存场景**：同时标注人员与机械，适用于**人机安全距离预警**、**违规作业识别**等任务。
- **双标注格式**：兼容 Ultralytics YOLO、MMDetection、Detectron2 等主流框架。
- **实用性强**：可直接用于智慧工地AI监控系统、施工安全合规性自动检查等落地场景。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7af101b8b10d41b3acd9e051e2d56997.png)
。

---

## 📊 一、数据集信息表

| 项目 | 内容 |
|------|------|
| **数据集名称** | 重型机械及人员检测数据集 |
| **总图像数量** | 4,972 张 |
| **总标注框数** | 9,631 个 |
| **类别数量** | 13 类 |
| **标注格式** | ✅ YOLO 格式（`.txt`）<br>✅ VOC 格式（`.xml`） |
| **应用场景** | 智慧工地、施工安全监控、人机协同分析 |

### 🔢 类别分布详情

| 类别（英文） | 中文名称 | 标注框数 |
|--------------|----------|----------|
| `mobile_crane`         | 移动式起重机     | 589  |
| `tower_crane`          | 塔式起重机       | 235  |
| `wheel_loader`         | 轮式装载机       | 921  |
| `concrete_mixer_truck` | 混凝土搅拌车     | 426  |
| `backhoe_loader`       | 挖掘装载机       | 692  |
| `excavator`            | 挖掘机           | 1,350 |
| `person`               | 人员             | 1,270 |
| `helmet`               | 安全帽           | 374  |
| `dozer`                | 推土机           | 536  |
| `dump_truck`           | 自卸卡车         | 1,808 |
| `grader`               | 平地机           | 639  |
| `compactor`            | 压路机           | 583  |
| `vest`                 | 反光背心         | 208  |
| **总计**               | —                | **9,631** |

---

## 🛠️ 二、YOLOv8 训练代码（推荐使用）

> ✅ 使用官方 `ultralytics==8.0+`，支持 YOLOv8n/s/m/l/x  
> ✅ 自动兼容 YOLO 格式数据集

### 1. 目录结构建议

```
HeavyEquipment_Dataset/
├── images/
│   ├── train/      # 3500+ 张
│   ├── val/        # ~1000 张
│   └── test/       # （可选）
├── labels/
│   ├── train/
│   └── val/
├── heavy_equipment.yaml
└── train_heavy.py
```

---

### 2. 数据配置文件：`heavy_equipment.yaml`

```yaml
# heavy_equipment.yaml
path: ./HeavyEquipment_Dataset
train: images/train
val: images/val
test: images/test  # 可选

nc: 13
names: [
  'mobile_crane',
  'tower_crane',
  'wheel_loader',
  'concrete_mixer_truck',
  'backhoe_loader',
  'excavator',
  'person',
  'helmet',
  'dozer',
  'dump_truck',
  'grader',
  'compactor',
  'vest'
]
```

---

### 3. 训练脚本：`train_heavy.py`

```python
# train_heavy.py
from ultralytics import YOLO
import torch

# 检查 CUDA 是否可用
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# 加载预训练模型（YOLOv8m，平衡精度与速度）
model = YOLO('yolov8m.pt')

# 开始训练
results = model.train(
    data='heavy_equipment.yaml',     # 数据配置文件路径
    epochs=100,                      # 建议 80~150 轮
    imgsz=640,                       # 输入图像尺寸
    batch=16,                        # 根据 GPU 显存调整（如 32/64）
    name='heavy_equipment_yolov8m',  # 实验名称
    device=device,                   # 自动选择 CPU/GPU
    patience=20,                     # 早停（20轮无改善则停止）
    save=True,                       # 保存最佳模型
    plots=True,                      # 生成训练曲线图
    exist_ok=False                   # 若实验名已存在则报错
)

# 验证模型性能
metrics = model.val(data='heavy_equipment.yaml', split='val')
print(f"\n✅ 验证结果:")
print(f"mAP@0.5:     {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
```

---

### 4. 安装依赖（`requirements.txt`）

```txt
ultralytics==8.2.0
torch>=1.10.0
torchvision>=0.11.0
opencv-python>=4.6.0
numpy>=1.21.0
Pillow>=9.0.0
```

安装命令：
```bash
pip install -r requirements.txt
```

---

### 5. 启动训练

```bash
python train_heavy.py
```

训练完成后，模型将保存在：
```
runs/detect/heavy_equipment_yolov8m/weights/best.pt
```

---

## 🔁 三、VOC 格式转 YOLO（如需）

若原始数据为 VOC（`.xml`），可使用以下脚本转换：

```python
# voc_to_yolo.py
import xml.etree.ElementTree as ET
import os

classes = [
    'mobile_crane', 'tower_crane', 'wheel_loader', 'concrete_mixer_truck',
    'backhoe_loader', 'excavator', 'person', 'helmet', 'dozer',
    'dump_truck', 'grader', 'compactor', 'vest'
]

def convert_bbox(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    x *= dw
    w *= dw
    y *= dh
    h *= dh
    return (x, y, w, h)

def convert_annotation(xml_path, txt_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    with open(txt_path, 'w') as out_file:
        for obj in root.iter('object'):
            cls = obj.find('name').text
            if cls not in classes:
                continue
            cls_id = classes.index(cls)
            xmlbox = obj.find('bndbox')
            b = (
                float(xmlbox.find('xmin').text),
                float(xmlbox.find('xmax').text),
                float(xmlbox.find('ymin').text),
                float(xmlbox.find('ymax').text)
            )
            bb = convert_bbox((w, h), b)
            out_file.write(f"{cls_id} {' '.join([str(a) for a in bb])}\n")

# 示例：批量转换
voc_dir = 'Annotations'
yolo_dir = 'labels/train'
os.makedirs(yolo_dir, exist_ok=True)

for xml_file in os.listdir(voc_dir):
    if xml_file.endswith('.xml'):
        xml_path = os.path.join(voc_dir, xml_file)
        txt_path = os.path.join(yolo_dir, xml_file.replace('.xml', '.txt'))
        convert_annotation(xml_path, txt_path)
```

---


