---
date: "2026-04-12"
title: "数据集构造方案 — CoPhy & CLEVRER"
tags:
  - 数据集
  - CoPhy
  - CLEVRER
  - 数据处理
  - world-model
  - 物理推理
status: ready-to-execute
related:
  - "[[LLM Rule World Model - Implementation Plan]]"
  - "[[LLM Rule World Model]]"
---

# 数据集构造方案 — CoPhy & CLEVRER

> 本文档说明如何下载、解析并构造适用于 [[LLM Rule World Model - Implementation Plan]] 各模块的训练/评估数据。  
> 目标：从两个数据集中分别提取 **视频帧序列、物理属性 GT、场景图 GT、碰撞事件 GT**，最终输出统一格式的 `sample.json`。

---

## 0. 两个数据集概览对比

| 维度 | CoPhy | CLEVRER |
|------|-------|---------|
| **来源** | LIRIS / ICLR 2020 | MIT CSAIL / ICLR 2020 |
| **场景类型** | 积木塔、球体碰撞（3D，PyBullet 生成） | 多物体碰撞（3D，Bullet + Blender） |
| **视频数量** | ~2,000+ 对（有/无反事实） | 20,000 段 |
| **分辨率** | 448 × 448 | 480 × 320 |
| **帧率** | 4 fps，6 秒/段 | 25 fps，5 秒/段（128 帧） |
| **物理属性 GT** | ✅ mass, friction（confounders.npy） | ⚠️ 无直接标注（material 可推断弹性） |
| **3D 轨迹 GT** | ✅ states.npy（位置+速度+姿态） | ✅ motion_trajectory（位置+速度） |
| **碰撞事件 GT** | ⚠️ 间接（通过状态变化推断） | ✅ collision 字段（帧+物体ID） |
| **场景图 GT** | 需从 states + bboxes 构造 | 需从 JSON annotation 构造 |
| **用于实验** | M1 属性估计精度、M3/M5 rollout 一致性 | M4 事件检测、M5 LLM 推演准确率 |

---

## 1. CoPhy 数据集

### 1.1 下载

```bash
# 方式一：官方 IEEE DataPort（需注册）
# DOI: 10.21227/ps5q-8m55
# 访问 https://ieee-dataport.org/documents/cophy-counterfactual-learning-physical-dynamics

# 方式二：官方项目页
# https://projet.liris.cnrs.fr/cophy/

# 方式三：FilteredCoPhy（推荐，112×112 小尺寸，含完整 GT）
git clone https://github.com/filteredcophy/FilteredCoPhy
# 数据下载按 README 指引操作
```

### 1.2 原始目录结构

```
cophy/
├── ballsCF/
│   ├── 2/                        # 2 个球的场景
│   │   ├── 00000/
│   │   │   ├── ab/               # 观测序列（原始情形）
│   │   │   │   ├── rgb.mp4       # RGB 视频
│   │   │   │   ├── segm.mp4      # 分割视频（每个物体不同颜色）
│   │   │   │   ├── bboxes.npy    # 2D Bounding Box，shape: (T, K, 4)
│   │   │   │   └── states.npy    # 3D 状态，shape: (T, K, 13)
│   │   │   ├── cd/               # 反事实序列（改变初始条件）
│   │   │   │   └── ...（同上）
│   │   │   ├── confounders.npy   # 物理属性 GT
│   │   │   └── explanations.txt  # 文字说明
│   │   └── 00001/ ...
│   ├── 3/ ... （3 个球）
│   ├── 4/ ...
│   ├── 5/ ...
│   └── 6/ ...（最多 6 个球）
├── blocktowerCF/
│   ├── 00000/
│   │   ├── ab/ cd/
│   │   ├── confounders.npy
│   │   └── stability_label.txt   # 是否倒塌（0/1）
│   └── ...
└── collisionCF/
    ├── 00000/
    │   ├── ab/ cd/
    │   └── confounders.npy
    └── ...
```

### 1.3 关键文件格式详解

#### `states.npy` — 3D 状态序列

```python
import numpy as np
states = np.load("states.npy")
# shape: (T, K, 13)
#   T = 时间步数（ballsCF 约 24 步，4fps × 6s）
#   K = 物体数量
#   D = 13 维:
#     states[:, :, 0:3]   → 3D 位置 (x, y, z)
#     states[:, :, 3:7]   → 四元数姿态 (qx, qy, qz, qw)
#     states[:, :, 7:10]  → 线速度 (vx, vy, vz)
#     states[:, :, 10:13] → 角速度 (wx, wy, wz)
```

#### `confounders.npy` — 物理属性 GT

```python
confounders = np.load("confounders.npy")

# BallsCF: shape (K, 2)
#   confounders[:, 0]  → 每个球的质量 (mass)
#   confounders[:, 1]  → 弹性系数 (restitution) [部分版本]

# BlocktowerCF: shape (K, 2)
#   confounders[:, 0]  → 每个积木的质量 (mass)
#   confounders[:, 1]  → 摩擦系数 (friction)

# CollisionCF: shape (K, 2)
#   confounders[:, 0]  → 质量 (mass)
#   confounders[:, 1]  → 初始速度大小 (initial_speed)
```

#### `bboxes.npy` — 2D 边界框

```python
bboxes = np.load("bboxes.npy")
# shape: (T, K, 4)
#   每个物体每帧的 [x_min, y_min, x_max, y_max]（像素坐标）
```

#### `colors.txt` — 物体颜色

```
red
blue
green
```
（每行一个物体的颜色名称）

### 1.4 数据处理步骤

#### Step 1：提取视频帧

```python
# cophy_preprocess/extract_frames.py
import cv2
import os
import numpy as np
from pathlib import Path

def extract_frames(video_path: str, output_dir: str, sample_every: int = 1):
    """
    从 mp4 中提取帧，保存为 PNG
    
    Args:
        video_path: rgb.mp4 路径
        output_dir: 输出帧目录
        sample_every: 每 N 帧采样一次（降低帧率）
    """
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    
    frame_idx = 0
    saved_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_every == 0:
            out_path = os.path.join(output_dir, f"frame_{saved_idx:04d}.png")
            cv2.imwrite(out_path, frame)
            saved_idx += 1
        frame_idx += 1
    cap.release()
    return saved_idx

def process_cophy_sample(sample_dir: str, output_base: str):
    """处理单个 CoPhy 样本"""
    sample_dir = Path(sample_dir)
    sample_id = sample_dir.name
    
    for seq in ["ab", "cd"]:
        seq_dir = sample_dir / seq
        out_dir = Path(output_base) / sample_id / seq / "frames"
        extract_frames(str(seq_dir / "rgb.mp4"), str(out_dir))
        
        # 同样提取分割帧（用于物体追踪）
        seg_out_dir = Path(output_base) / sample_id / seq / "segm_frames"
        extract_frames(str(seq_dir / "segm.mp4"), str(seg_out_dir))
```

#### Step 2：构造 AttributeDB Ground Truth

```python
# cophy_preprocess/build_attribute_gt.py
import numpy as np
import json
from pathlib import Path

def build_attribute_gt(sample_dir: str) -> dict:
    """
    从 confounders.npy 和 colors.txt 构造物理属性 GT
    
    Returns:
        attribute_gt: {
            "objects": [
                {
                    "object_id": "obj_0",
                    "color": "red",
                    "mass": 1.5,
                    "friction": 0.3,         # BlocktowerCF 有
                    "restitution": 0.8,       # BallsCF 有
                    "mass_rank": 1,           # 在场景中的质量排名（1=最轻）
                    "mass_relative": "obj_0 比 obj_1 轻 2 倍"
                }
            ],
            "dataset_type": "ballsCF",
            "sample_id": "00000"
        }
    """
    sample_dir = Path(sample_dir)
    
    # 加载物理属性
    confounders = np.load(sample_dir / "confounders.npy")
    
    # 加载颜色
    with open(sample_dir / "ab" / "colors.txt") as f:
        colors = [line.strip() for line in f.readlines()]
    
    num_objects = len(colors)
    masses = confounders[:, 0]
    
    # 构造排名
    mass_ranks = np.argsort(np.argsort(masses)) + 1  # 1=最轻
    
    objects = []
    for i in range(num_objects):
        obj = {
            "object_id": f"obj_{i}",
            "color": colors[i] if i < len(colors) else f"object_{i}",
            "mass": float(masses[i]),
            "mass_rank": int(mass_ranks[i]),
        }
        
        # 根据数据集类型添加额外属性
        if confounders.shape[1] > 1:
            obj["friction_or_restitution"] = float(confounders[i, 1])
        
        # 构造相对质量描述
        if i > 0:
            ratio = masses[i] / masses[0]
            if ratio > 1.1:
                obj["mass_relative"] = f"obj_{i} 比 obj_0 重 {ratio:.1f} 倍"
            elif ratio < 0.9:
                obj["mass_relative"] = f"obj_{i} 比 obj_0 轻 {1/ratio:.1f} 倍"
            else:
                obj["mass_relative"] = f"obj_{i} 与 obj_0 质量相近"
        
        objects.append(obj)
    
    # 生成所有物体对的相对关系描述
    pairwise_relations = []
    for i in range(num_objects):
        for j in range(i+1, num_objects):
            ratio = masses[i] / masses[j]
            if ratio > 1.05:
                rel = f"obj_{i}({colors[i]}) 比 obj_{j}({colors[j]}) 重 {ratio:.1f} 倍"
            elif ratio < 0.95:
                rel = f"obj_{i}({colors[i]}) 比 obj_{j}({colors[j]}) 轻 {1/ratio:.1f} 倍"
            else:
                rel = f"obj_{i}({colors[i]}) 与 obj_{j}({colors[j]}) 质量相近"
            pairwise_relations.append(rel)
    
    return {
        "objects": objects,
        "pairwise_mass_relations": pairwise_relations,
        "sample_id": sample_dir.name
    }
```

#### Step 3：构造场景图 Ground Truth（逐帧）

```python
# cophy_preprocess/build_scene_graph_gt.py
import numpy as np
import json
from pathlib import Path

def build_scene_graph_sequence(sample_dir: str, seq: str = "ab") -> list:
    """
    从 states.npy 和 bboxes.npy 构造每帧的场景图 GT
    
    Returns:
        scene_graphs: List[dict]，每个元素是一帧的场景图
    """
    sample_dir = Path(sample_dir)
    seq_dir = sample_dir / seq
    
    states = np.load(seq_dir / "states.npy")   # (T, K, 13)
    bboxes = np.load(seq_dir / "bboxes.npy")   # (T, K, 4)
    
    with open(seq_dir / "colors.txt") as f:
        colors = [line.strip() for line in f.readlines()]
    
    T, K, _ = states.shape
    scene_graphs = []
    
    for t in range(T):
        nodes = []
        for k in range(K):
            pos = states[t, k, 0:3].tolist()       # [x, y, z]
            quat = states[t, k, 3:7].tolist()       # [qx, qy, qz, qw]
            vel = states[t, k, 7:10].tolist()       # [vx, vy, vz]
            ang_vel = states[t, k, 10:13].tolist()  # [wx, wy, wz]
            bbox = bboxes[t, k, :].tolist()         # [x_min, y_min, x_max, y_max]
            
            speed = float(np.linalg.norm(vel))
            
            nodes.append({
                "object_id": f"obj_{k}",
                "color": colors[k] if k < len(colors) else f"obj_{k}",
                "position_3d": pos,
                "quaternion": quat,
                "velocity_3d": vel,
                "angular_velocity": ang_vel,
                "bbox_2d": bbox,
                "speed": speed,
                "is_moving": speed > 0.05,  # 速度阈值判断是否在运动
            })
        
        # 构造边（物体间关系）
        edges = _compute_edges(states[t], K)
        
        scene_graphs.append({
            "frame_idx": t,
            "nodes": nodes,
            "edges": edges
        })
    
    return scene_graphs

def _compute_edges(states_t: np.ndarray, K: int) -> list:
    """计算当前帧物体间的关系边"""
    edges = []
    for i in range(K):
        for j in range(i+1, K):
            pos_i = states_t[i, 0:3]
            pos_j = states_t[j, 0:3]
            distance = float(np.linalg.norm(pos_i - pos_j))
            
            vel_i = states_t[i, 7:10]
            vel_j = states_t[j, 7:10]
            
            # 判断接近/远离
            relative_vel = vel_i - vel_j
            direction = pos_j - pos_i
            approaching = float(np.dot(relative_vel, direction)) > 0
            
            edges.append({
                "from": f"obj_{i}",
                "to": f"obj_{j}",
                "distance_3d": distance,
                "relation": "approaching" if approaching else "receding",
                "will_collide_soon": distance < 0.3 and approaching  # 碰撞阈值
            })
    return edges
```

#### Step 4：从状态变化推断碰撞事件

```python
# cophy_preprocess/detect_collision_events.py
import numpy as np

def detect_collisions_from_states(states: np.ndarray, 
                                   velocity_change_threshold: float = 0.3) -> list:
    """
    通过速度突变检测碰撞事件
    
    Args:
        states: (T, K, 13) 状态数组
        velocity_change_threshold: 速度变化超过此值视为碰撞
    Returns:
        events: [{frame_idx, object_ids, velocity_change}]
    """
    T, K, _ = states.shape
    events = []
    
    for t in range(1, T):
        frame_events = []
        for k in range(K):
            vel_prev = states[t-1, k, 7:10]
            vel_curr = states[t, k, 7:10]
            delta_v = np.linalg.norm(vel_curr - vel_prev)
            
            if delta_v > velocity_change_threshold:
                frame_events.append({
                    "object_id": f"obj_{k}",
                    "velocity_change": float(delta_v),
                    "vel_before": vel_prev.tolist(),
                    "vel_after": vel_curr.tolist()
                })
        
        if len(frame_events) >= 2:  # 至少两个物体同时速度改变 → 碰撞
            events.append({
                "frame_idx": t,
                "involved_objects": [e["object_id"] for e in frame_events],
                "details": frame_events,
                "event_type": "collision"
            })
    
    return events
```

#### Step 5：输出统一格式 sample.json

```python
# cophy_preprocess/build_sample_json.py
import json
from pathlib import Path

def build_cophy_sample(sample_dir: str, output_path: str):
    """
    整合所有预处理结果，输出统一的 sample.json
    """
    sample_dir = Path(sample_dir)
    
    # 加载各部分
    attribute_gt = build_attribute_gt(str(sample_dir))
    scene_graphs_ab = build_scene_graph_sequence(str(sample_dir), seq="ab")
    scene_graphs_cd = build_scene_graph_sequence(str(sample_dir), seq="cd")
    
    import numpy as np
    states_ab = np.load(sample_dir / "ab" / "states.npy")
    collisions_ab = detect_collisions_from_states(states_ab)
    
    sample = {
        "meta": {
            "dataset": "CoPhy",
            "sample_id": sample_dir.name,
            "dataset_type": _infer_dataset_type(sample_dir),
            "num_objects": len(attribute_gt["objects"]),
            "num_frames": len(scene_graphs_ab),
        },
        "attribute_gt": attribute_gt,           # M1 评估用
        "scene_graphs_ab": scene_graphs_ab,     # M3/M5 评估用（观测序列）
        "scene_graphs_cd": scene_graphs_cd,     # 反事实序列（可选）
        "collision_events": collisions_ab,       # M4 评估用
        "frames_dir": str(sample_dir / "ab" / "frames"),  # 帧图像目录
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(sample, f, ensure_ascii=False, indent=2)
    
    return sample

def _infer_dataset_type(sample_dir: Path) -> str:
    parts = sample_dir.parts
    for part in parts:
        if "ballsCF" in part:
            return "ballsCF"
        elif "blocktowerCF" in part or "blocktower" in part.lower():
            return "blocktowerCF"
        elif "collisionCF" in part or "collision" in part.lower():
            return "collisionCF"
    return "unknown"
```

#### Step 6：批量处理所有样本

```python
# cophy_preprocess/run_preprocessing.py
import os
from pathlib import Path
from tqdm import tqdm
import json

def process_all_cophy(cophy_root: str, output_root: str, 
                       dataset_types: list = ["ballsCF", "collisionCF"]):
    """
    批量处理 CoPhy 所有样本
    
    Args:
        cophy_root: CoPhy 数据集根目录
        output_root: 输出目录
        dataset_types: 要处理的子数据集
    """
    cophy_root = Path(cophy_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    
    all_samples = []
    
    for dtype in dataset_types:
        dtype_dir = cophy_root / dtype
        if not dtype_dir.exists():
            print(f"Warning: {dtype_dir} not found, skipping")
            continue
        
        # ballsCF 有子目录（按球数分组）
        if dtype == "ballsCF":
            sample_dirs = []
            for num_balls_dir in sorted(dtype_dir.iterdir()):
                if num_balls_dir.is_dir():
                    sample_dirs.extend(sorted(num_balls_dir.iterdir()))
        else:
            sample_dirs = sorted(dtype_dir.iterdir())
        
        print(f"Processing {dtype}: {len(sample_dirs)} samples")
        
        for sample_dir in tqdm(sample_dirs):
            if not sample_dir.is_dir():
                continue
            
            out_path = output_root / dtype / f"{sample_dir.name}.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            
            try:
                # 提取帧
                process_cophy_sample(str(sample_dir), str(output_root / dtype))
                # 构造 JSON
                sample = build_cophy_sample(str(sample_dir), str(out_path))
                all_samples.append({
                    "sample_id": sample_dir.name,
                    "dtype": dtype,
                    "json_path": str(out_path)
                })
            except Exception as e:
                print(f"Error processing {sample_dir}: {e}")
    
    # 生成 index 文件
    with open(output_root / "index.json", "w") as f:
        json.dump(all_samples, f, indent=2)
    
    print(f"Done. {len(all_samples)} samples processed.")

# 运行
if __name__ == "__main__":
    process_all_cophy(
        cophy_root="/data/cophy",
        output_root="/data/cophy_processed",
        dataset_types=["ballsCF", "collisionCF"]
    )
```

---

## 2. CLEVRER 数据集

### 2.1 下载

```bash
# 官方下载（data.csail.mit.edu）
# 参考 README: https://data.csail.mit.edu/clevrer/README.txt

# 视频（训练集）
wget -r -np -nH --cut-dirs=1 \
  https://data.csail.mit.edu/clevrer/videos/train/ \
  -P /data/clevrer/videos/

# 注释文件（训练+验证）
wget https://data.csail.mit.edu/clevrer/annotations/train.json \
     -O /data/clevrer/annotations/train.json
wget https://data.csail.mit.edu/clevrer/annotations/validation.json \
     -O /data/clevrer/annotations/validation.json

# 问题文件（可选，用于 LLM 推演能力评估）
wget https://data.csail.mit.edu/clevrer/questions/train.json \
     -O /data/clevrer/questions/train.json

# Kaggle 镜像（备选）
# https://www.kaggle.com/datasets/timoboz/clevrer-dataset
```

### 2.2 数据集规模

| 分割 | 视频 ID 范围 | 视频数量 | 有 Annotation |
|------|------------|---------|--------------|
| train | 0 – 9,999 | 10,000 | ✅ |
| validation | 10,000 – 14,999 | 5,000 | ✅ |
| test | 15,000 – 19,999 | 5,000 | ❌（无 annotation） |

### 2.3 原始目录结构

```
clevrer/
├── videos/
│   ├── train/
│   │   ├── video_00000-01000/
│   │   │   ├── video_00000.mp4    # 5秒，128帧，480×320
│   │   │   ├── video_00001.mp4
│   │   │   └── ...
│   │   └── video_01000-02000/ ...
│   └── validation/ ...
│
├── annotations/
│   ├── train.json                  # 训练集所有标注（大文件）
│   └── validation.json
│
└── questions/
    ├── train.json
    └── validation.json
```

### 2.4 Annotation JSON 格式详解

```json
{
  "scene_index": 0,
  "video_filename": "video_00000.mp4",
  
  "object_property": [
    {
      "object_id": 0,
      "color": "gray",
      "material": "metal",
      "shape": "sphere"
    },
    {
      "object_id": 1,
      "color": "red",
      "material": "rubber",
      "shape": "cube"
    }
  ],
  
  "motion_trajectory": [
    {
      "frame_id": 0,
      "objects": [
        {
          "object_id": 0,
          "location": [3.2, -1.5, 0.35],
          "orientation": [0.0, 0.0, 0.0, 1.0],
          "velocity": [1.2, 0.0, 0.0],
          "angular_velocity": [0.0, 0.0, 0.0],
          "inside_camera_view": true
        },
        {
          "object_id": 1,
          "location": [-1.0, 2.0, 0.5],
          "orientation": [0.0, 0.0, 0.707, 0.707],
          "velocity": [0.0, 0.0, 0.0],
          "angular_velocity": [0.0, 0.0, 0.0],
          "inside_camera_view": true
        }
      ]
    }
  ],
  
  "collision": [
    {
      "object_ids": [0, 1],
      "frame_id": 42,
      "location": [1.1, 0.25, 0.35]
    }
  ]
}
```

**关键字段说明**：
- `material`: `"metal"` → 高弹性（restitution ≈ 0.9）；`"rubber"` → 低弹性（restitution ≈ 0.5）
- `motion_trajectory`: 每帧都有，共 128 帧
- `velocity`: 单位 m/s（Bullet 物理引擎坐标系）
- `collision.frame_id`: 碰撞发生的具体帧编号（精确 GT）

### 2.5 数据处理步骤

#### Step 1：解析 Annotation JSON → 按视频拆分

```python
# clevrer_preprocess/parse_annotations.py
import json
from pathlib import Path
from tqdm import tqdm

def split_annotation_by_video(annotation_file: str, output_dir: str):
    """
    将 train.json（包含所有视频标注）拆分为每个视频一个 JSON 文件
    
    Args:
        annotation_file: train.json 或 validation.json 路径
        output_dir: 输出目录（每个视频一个 .json）
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(annotation_file, "r") as f:
        annotations = json.load(f)
    
    print(f"Total annotations: {len(annotations)}")
    
    for ann in tqdm(annotations):
        scene_idx = ann["scene_index"]
        out_path = output_dir / f"scene_{scene_idx:05d}.json"
        
        with open(out_path, "w") as f:
            json.dump(ann, f, indent=2)
    
    print(f"Split complete: {len(annotations)} files → {output_dir}")
```

#### Step 2：提取视频帧

```python
# clevrer_preprocess/extract_frames.py
import cv2
import os
from pathlib import Path
from tqdm import tqdm

def extract_clevrer_frames(video_path: str, output_dir: str, 
                            sample_every: int = 5):
    """
    从 CLEVRER mp4 提取帧
    
    CLEVRER 视频参数：
    - 25 fps，5 秒，128 帧，480×320
    - sample_every=5 → 约 25 帧（每 0.2 秒一帧）
    - sample_every=1 → 全 128 帧
    
    Args:
        sample_every: 采样间隔（原始 25fps，5→每秒 5 帧）
    """
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    
    frame_idx = 0
    saved_idx = 0
    frames_info = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_every == 0:
            out_path = os.path.join(output_dir, f"frame_{frame_idx:04d}.png")
            cv2.imwrite(out_path, frame)
            frames_info.append({
                "saved_idx": saved_idx,
                "original_frame_idx": frame_idx,
                "timestamp_sec": frame_idx / 25.0
            })
            saved_idx += 1
        frame_idx += 1
    
    cap.release()
    return frames_info
```

#### Step 3：构造物理属性 GT（从 material 推断弹性）

```python
# clevrer_preprocess/build_attribute_gt.py

# CLEVRER 没有 mass/friction 直接标注，但 material 可以推断弹性
MATERIAL_PHYSICS = {
    "metal": {
        "elasticity": "高",
        "restitution_range": [0.8, 0.95],
        "restitution_estimate": 0.9,
        "surface": "光滑",
        "relative_density": "重"
    },
    "rubber": {
        "elasticity": "中",
        "restitution_range": [0.4, 0.6],
        "restitution_estimate": 0.5,
        "surface": "较粗糙",
        "relative_density": "轻"
    }
}

SHAPE_PHYSICS = {
    "sphere": {"rolling_friction": "低", "contact_type": "点接触"},
    "cube": {"rolling_friction": "高", "contact_type": "面接触"},
    "cylinder": {"rolling_friction": "中", "contact_type": "线接触"}
}

def build_clevrer_attribute_gt(annotation: dict) -> dict:
    """
    从 CLEVRER annotation 构造属性 GT
    
    注意：CLEVRER 无质量 GT，material 可作为弹性代理变量
    """
    objects = []
    for obj in annotation["object_property"]:
        mat = obj["material"]
        shape = obj["shape"]
        
        physics = {
            **MATERIAL_PHYSICS.get(mat, {}),
            **SHAPE_PHYSICS.get(shape, {})
        }
        
        objects.append({
            "object_id": obj["object_id"],
            "color": obj["color"],
            "material": mat,
            "shape": shape,
            "inferred_physics": physics,
            # CLEVRER 无法推断质量排名（所有物体质量相近）
            "mass_rank": None,
            "note": "CLEVRER 无质量 GT；material 可作为弹性代理"
        })
    
    return {
        "objects": objects,
        "dataset": "CLEVRER",
        "scene_index": annotation["scene_index"],
        "limitation": "无质量GT，弹性由material推断，精度有限"
    }
```

#### Step 4：构造逐帧场景图 GT

```python
# clevrer_preprocess/build_scene_graph_gt.py
import numpy as np

def build_clevrer_scene_graph_sequence(annotation: dict, 
                                        collision_lookup: dict,
                                        sample_every: int = 5) -> list:
    """
    从 motion_trajectory 构造逐帧场景图 GT
    
    Args:
        annotation: 单个视频的标注 dict
        collision_lookup: {frame_id: [collision_event, ...]}
        sample_every: 与帧提取保持一致
    Returns:
        scene_graphs: List[dict]
    """
    # 构造碰撞查找表
    collision_lookup = {}
    for col in annotation.get("collision", []):
        fid = col["frame_id"]
        if fid not in collision_lookup:
            collision_lookup[fid] = []
        collision_lookup[fid].append(col)
    
    # 物体属性字典
    obj_props = {obj["object_id"]: obj 
                 for obj in annotation["object_property"]}
    
    scene_graphs = []
    
    for frame_data in annotation["motion_trajectory"]:
        fid = frame_data["frame_id"]
        
        # 采样控制
        if fid % sample_every != 0:
            continue
        
        nodes = []
        for obj_state in frame_data["objects"]:
            if not obj_state.get("inside_camera_view", True):
                continue
            
            oid = obj_state["object_id"]
            props = obj_props.get(oid, {})
            vel = obj_state["velocity"]
            speed = float(np.linalg.norm(vel))
            
            # 速度方向（定性）
            vel_direction = _velocity_to_direction(vel)
            
            nodes.append({
                "object_id": oid,
                "color": props.get("color", "unknown"),
                "material": props.get("material", "unknown"),
                "shape": props.get("shape", "unknown"),
                "location_3d": obj_state["location"],
                "velocity_3d": vel,
                "angular_velocity": obj_state.get("angular_velocity", [0, 0, 0]),
                "speed": speed,
                "velocity_direction_qualitative": vel_direction,
                "is_moving": speed > 0.1,
            })
        
        # 构造边
        edges = _build_edges_from_locations(nodes)
        
        # 当前帧是否有碰撞
        collisions_this_frame = collision_lookup.get(fid, [])
        
        scene_graphs.append({
            "frame_id": fid,
            "sampled_idx": fid // sample_every,
            "timestamp_sec": fid / 25.0,
            "nodes": nodes,
            "edges": edges,
            "collision_events": collisions_this_frame,
            "has_collision": len(collisions_this_frame) > 0
        })
    
    return scene_graphs

def _velocity_to_direction(vel: list) -> str:
    """将 3D 速度向量转换为定性方向描述"""
    vx, vy, vz = vel
    speed = (vx**2 + vy**2 + vz**2) ** 0.5
    if speed < 0.1:
        return "静止"
    
    directions = []
    if abs(vx) > 0.2 * speed:
        directions.append("向右" if vx > 0 else "向左")
    if abs(vy) > 0.2 * speed:
        directions.append("向前" if vy > 0 else "向后")
    if abs(vz) > 0.1 * speed:
        directions.append("向上" if vz > 0 else "向下")
    
    return "、".join(directions) if directions else "缓慢移动"

def _build_edges_from_locations(nodes: list) -> list:
    """根据位置计算物体间关系边"""
    edges = []
    for i in range(len(nodes)):
        for j in range(i+1, len(nodes)):
            pos_i = np.array(nodes[i]["location_3d"])
            pos_j = np.array(nodes[j]["location_3d"])
            distance = float(np.linalg.norm(pos_i - pos_j))
            
            edges.append({
                "from": nodes[i]["object_id"],
                "to": nodes[j]["object_id"],
                "distance_3d": round(distance, 3),
                "proximity": "近" if distance < 1.5 else ("中" if distance < 3.0 else "远")
            })
    return edges
```

#### Step 5：输出统一格式 sample.json

```python
# clevrer_preprocess/build_sample_json.py
import json
from pathlib import Path

def build_clevrer_sample(annotation: dict, frames_info: list, 
                          frames_dir: str, output_path: str):
    """整合为统一 sample.json"""
    
    attribute_gt = build_clevrer_attribute_gt(annotation)
    scene_graphs = build_clevrer_scene_graph_sequence(annotation, {})
    
    # 构造碰撞事件列表
    collision_events = [
        {
            "frame_id": col["frame_id"],
            "involved_objects": col["object_ids"],
            "location": col.get("location", []),
            "event_type": "collision"
        }
        for col in annotation.get("collision", [])
    ]
    
    sample = {
        "meta": {
            "dataset": "CLEVRER",
            "scene_index": annotation["scene_index"],
            "video_filename": annotation["video_filename"],
            "total_frames": 128,
            "fps": 25,
            "duration_sec": 5.0,
            "num_objects": len(annotation["object_property"]),
            "num_collisions": len(annotation.get("collision", [])),
        },
        "attribute_gt": attribute_gt,          # M1 评估（弹性代理）
        "scene_graphs": scene_graphs,           # M3/M5 评估
        "collision_events": collision_events,   # M4 评估（精确 GT）
        "frames_info": frames_info,             # 帧采样元信息
        "frames_dir": frames_dir,
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(sample, f, ensure_ascii=False, indent=2)
    
    return sample
```

#### Step 6：批量处理所有 CLEVRER 样本

```python
# clevrer_preprocess/run_preprocessing.py
import json
from pathlib import Path
from tqdm import tqdm

def process_all_clevrer(clevrer_root: str, output_root: str,
                         split: str = "train",
                         max_samples: int = None,
                         sample_every: int = 5):
    """
    批量处理 CLEVRER 数据集
    
    Args:
        clevrer_root: CLEVRER 根目录（含 videos/, annotations/）
        output_root: 输出目录
        split: "train" 或 "validation"
        max_samples: 调试时限制处理数量（None=全部）
        sample_every: 视频帧采样间隔
    """
    clevrer_root = Path(clevrer_root)
    output_root = Path(output_root) / split
    output_root.mkdir(parents=True, exist_ok=True)
    
    # 加载 annotation
    ann_file = clevrer_root / "annotations" / f"{split}.json"
    with open(ann_file) as f:
        all_annotations = json.load(f)
    
    if max_samples:
        all_annotations = all_annotations[:max_samples]
    
    print(f"Processing {len(all_annotations)} CLEVRER {split} samples...")
    
    index = []
    
    for ann in tqdm(all_annotations):
        scene_idx = ann["scene_index"]
        video_name = ann["video_filename"]
        
        # 视频路径（CLEVRER 按每 1000 个视频分一个子目录）
        folder_start = (scene_idx // 1000) * 1000
        folder_end = folder_start + 1000
        video_folder = f"video_{folder_start:05d}-{folder_end:05d}"
        video_path = clevrer_root / "videos" / split / video_folder / video_name
        
        if not video_path.exists():
            print(f"Warning: Video not found: {video_path}")
            continue
        
        # 提取帧
        frames_dir = output_root / f"scene_{scene_idx:05d}" / "frames"
        frames_info = extract_clevrer_frames(
            str(video_path), str(frames_dir), sample_every=sample_every
        )
        
        # 构造 sample.json
        out_path = output_root / f"scene_{scene_idx:05d}" / "sample.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            build_clevrer_sample(
                annotation=ann,
                frames_info=frames_info,
                frames_dir=str(frames_dir),
                output_path=str(out_path)
            )
            index.append({
                "scene_index": scene_idx,
                "json_path": str(out_path),
                "num_collisions": len(ann.get("collision", [])),
                "num_objects": len(ann["object_property"])
            })
        except Exception as e:
            print(f"Error at scene {scene_idx}: {e}")
    
    # 保存 index
    with open(output_root / "index.json", "w") as f:
        json.dump(index, f, indent=2)
    
    print(f"Done. {len(index)} samples → {output_root}")

if __name__ == "__main__":
    process_all_clevrer(
        clevrer_root="/data/clevrer",
        output_root="/data/clevrer_processed",
        split="train",
        max_samples=1000,    # 先试跑 1000 个
        sample_every=5
    )
```

---

## 3. 统一数据格式（两数据集共用）

处理完成后，两个数据集的每个样本均输出为同一格式，便于下游模块直接调用：

```
processed_data/
├── cophy/
│   ├── ballsCF/
│   │   ├── 00000/
│   │   │   ├── sample.json      ← 统一格式
│   │   │   ├── ab/frames/       ← 提取的帧 PNG
│   │   │   └── cd/frames/
│   │   └── ...
│   └── collisionCF/ ...
│   └── index.json               ← 所有样本的路径索引
│
└── clevrer/
    ├── train/
    │   ├── scene_00000/
    │   │   ├── sample.json      ← 统一格式
    │   │   └── frames/
    │   └── ...
    └── index.json
```

### 统一 `sample.json` 字段对照

| 字段 | CoPhy | CLEVRER | 用于模块 |
|------|-------|---------|---------|
| `meta` | ✅ | ✅ | 元信息 |
| `attribute_gt.objects[].mass` | ✅ GT 数值 | ❌ 无 | M1 精度评估 |
| `attribute_gt.objects[].mass_rank` | ✅ | ❌ | M1 排序评估 |
| `attribute_gt.objects[].restitution` | ✅ BallsCF | ⚠️ 从 material 推断 | M1 弹性评估 |
| `scene_graphs[].nodes[].velocity_3d` | ✅ | ✅ | M5 推演 GT |
| `collision_events` | ⚠️ 从速度突变推断 | ✅ 精确 GT | M4 评估 |
| `frames_dir` | ✅ | ✅ | M1/M3/M6 输入 |

---

## 4. 数据集用于各实验的对应关系

| 实验 | 使用数据集 | 使用字段 | 样本数量建议 |
|------|-----------|---------|------------|
| **实验 1** VLM 属性精度 | CoPhy BallsCF | `attribute_gt.mass_rank`, `confounders` | 全部 ~2000 |
| **实验 2** LLM 规则推演 | CLEVRER (train) | `scene_graphs`, `collision_events` | 1000 样本 |
| **实验 3** 多步 rollout | CoPhy BallsCF + CollisionCF | `scene_graphs_ab`, `attribute_gt` | 500 样本 |
| **实验 4** 真实视频泛化 | 自建 RealPhys | — | 100 段 |
| **实验 5** K 值消融 | CoPhy BallsCF | `scene_graphs_ab` | 200 样本 |
| **实验 6** VLM vs 专用模型 | CoPhy BallsCF | `attribute_gt.mass_rank` | 全部 |

### 推荐的实验子集划分

```python
# 从 index.json 按比例划分实验子集
SPLIT_CONFIG = {
    "cophy_ballsCF": {
        "train": 0.7,   # 不用于训练（我们是 inference-only），此处指"用于提示词优化"
        "val": 0.15,
        "test": 0.15    # 最终评估
    },
    "clevrer_train": {
        "llm_eval": 1000,    # 从 train 中取 1000 用于 M5 评估
        "held_out": 500      # 多步 rollout 测试
    }
}
```

---

## 5. 数据质量检查

处理完成后，运行以下检查脚本：

```python
# check_data_quality.py

def check_cophy_sample(sample_json_path: str) -> dict:
    """检查单个 CoPhy 样本的数据完整性"""
    import json, os
    
    with open(sample_json_path) as f:
        sample = json.load(f)
    
    issues = []
    
    # 检查帧目录
    if not os.path.exists(sample["frames_dir"]):
        issues.append("frames_dir not found")
    else:
        n_frames = len(os.listdir(sample["frames_dir"]))
        if n_frames == 0:
            issues.append("no frames extracted")
    
    # 检查 attribute_gt
    for obj in sample["attribute_gt"]["objects"]:
        if obj.get("mass") is None:
            issues.append(f"missing mass for {obj['object_id']}")
        if obj.get("mass_rank") is None:
            issues.append(f"missing mass_rank for {obj['object_id']}")
    
    # 检查 scene_graphs 非空
    if len(sample.get("scene_graphs_ab", sample.get("scene_graphs", []))) == 0:
        issues.append("empty scene_graphs")
    
    return {
        "path": sample_json_path,
        "valid": len(issues) == 0,
        "issues": issues,
        "n_frames": n_frames if "n_frames" in dir() else 0,
        "n_objects": sample["meta"]["num_objects"]
    }

def run_quality_check(index_path: str, max_check: int = 100):
    """批量质量检查"""
    import json
    from tqdm import tqdm
    
    with open(index_path) as f:
        index = json.load(f)
    
    results = []
    for entry in tqdm(index[:max_check]):
        json_path = entry.get("json_path") or entry.get("sample_json_path")
        result = check_cophy_sample(json_path)
        results.append(result)
    
    valid = sum(1 for r in results if r["valid"])
    print(f"Quality Check: {valid}/{len(results)} valid ({100*valid/len(results):.1f}%)")
    
    for r in results:
        if not r["valid"]:
            print(f"  ISSUE: {r['path']}: {r['issues']}")
    
    return results
```

---

## 6. 执行清单（Agent 执行用）

```
Phase 0: 环境准备
  □ pip install numpy opencv-python tqdm pathlib torch transformers
  □ 确认磁盘空间：CoPhy 约 10-50GB，CLEVRER 约 30GB

Phase 1: CoPhy 数据处理
  □ 从 IEEE DataPort 或官方页面下载 CoPhy
  □ 运行 extract_frames.py（ab + cd 序列）
  □ 运行 build_attribute_gt.py → 生成 attribute_gt
  □ 运行 build_scene_graph_gt.py → 生成 scene_graph_sequence
  □ 运行 detect_collision_events.py
  □ 运行 build_sample_json.py → 整合为 sample.json
  □ 运行 run_preprocessing.py 批量处理全部样本
  □ 运行 check_data_quality.py 验证数据完整性

Phase 2: CLEVRER 数据处理
  □ wget 下载 videos/train + annotations/train.json
  □ 运行 split_annotation_by_video.py
  □ 运行 extract_clevrer_frames.py（sample_every=5）
  □ 运行 build_clevrer_attribute_gt.py
  □ 运行 build_clevrer_scene_graph_sequence.py
  □ 运行 build_clevrer_sample.py → 整合
  □ 运行 process_all_clevrer.py 批量处理
  □ 运行质量检查

Phase 3: 数据验证（人工抽查）
  □ 随机抽取 10 个 CoPhy 样本，可视化 scene_graph_ab 前3帧
  □ 随机抽取 10 个 CLEVRER 样本，确认碰撞事件帧对应正确
  □ 统计 CoPhy mass_rank 分布（应均匀）
  □ 统计 CLEVRER collision 事件密度（平均每视频约 3-5 次碰撞）
```

---

## 7. 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| `states.npy` shape 不一致 | 不同子数据集物体数不同 | 按 K 分组处理，不要 hardcode K |
| CLEVRER 视频目录找不到 | 子目录命名是 `video_00000-01000` 格式 | 用 `(scene_idx // 1000) * 1000` 计算 |
| `colors.txt` 与 `states.npy` 物体数不对应 | 个别样本数据损坏 | 质量检查时跳过，记录到 bad_samples.txt |
| CLEVRER `inside_camera_view: false` | 物体在摄像机外 | 过滤掉该帧中不可见物体 |
| CoPhy 碰撞检测阈值不准 | 速度突变阈值需调整 | 对 BallsCF 用 0.2，BlocktowerCF 用 0.5 |

---

*文档版本: v1.0 | 创建: 2026-04-12 | 数据集版本: CoPhy (ICLR 2020), CLEVRER (ICLR 2020)*
