"""
CLEVRER dataset loader — reads preprocessed data produced by scripts/preprocess_clevrer.py
or works directly with raw per-video annotation JSONs + video files.

Expected preprocessed layout:
    processed/clevrer/train/
    ├── index.json
    ├── scene_00000/
    │   ├── frames/
    │   └── sample.json
    └── ...

Expected raw layout:
    clevrer/
    ├── videos/train/video_00000-01000/video_00000.mp4 ...
    └── annotations/annotation_00000-01000/annotation_00000.json ...
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from .base import DatasetLoader, VideoSample, register_loader

logger = logging.getLogger(__name__)

MATERIAL_PHYSICS = {
    "metal": {"elasticity": "high", "restitution_estimate": 0.9},
    "rubber": {"elasticity": "medium", "restitution_estimate": 0.5},
}


@register_loader("clevrer")
class CLEVRERLoader(DatasetLoader):

    dataset_name = "clevrer"

    def __init__(
        self,
        root: str,
        split: str = "train",
        conditioning_ratio: float = 0.4,
        max_samples: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(root, split)
        self.conditioning_ratio = conditioning_ratio
        self.samples: List[Dict[str, Any]] = []

        # Try preprocessed index first
        index_path = self.root / split / "index.json"
        if not index_path.exists():
            index_path = self.root / "index.json"

        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                self.samples = json.load(f)
            logger.info("CLEVRER [%s]: loaded %d entries from index.", split, len(self.samples))
        else:
            self._discover_samples()

        if max_samples:
            self.samples = self.samples[:max_samples]

    def _discover_samples(self):
        """Discover from preprocessed sample.json files or raw annotation JSONs."""
        # Preprocessed
        split_dir = self.root / self.split
        if split_dir.exists():
            for p in sorted(split_dir.rglob("sample.json")):
                self.samples.append({"json_path": str(p), "sample_dir": str(p.parent)})

        # Raw: find per-video annotations
        if not self.samples:
            ann_base = self.root / "annotations"
            if ann_base.exists():
                for p in sorted(ann_base.rglob("annotation_*.json")):
                    scene_idx = int(p.stem.split("_")[-1])
                    self.samples.append({"annotation_path": str(p), "scene_index": scene_idx, "raw": True})

        logger.info("CLEVRER [%s]: discovered %d samples.", self.split, len(self.samples))

    def _resolve_path(self, raw: str, fallback: Path | None = None) -> Path:
        """Resolve a path that may be absolute, root-relative, or CWD-relative."""
        p = Path(raw)
        if p.is_absolute() and p.exists():
            return p
        if p.exists():
            return p.resolve()
        candidate = self.root / p
        if candidate.exists():
            return candidate
        try:
            rel = p.relative_to(self.root)
            candidate2 = self.root / rel
            if candidate2.exists():
                return candidate2
        except ValueError:
            pass
        if fallback and fallback.exists():
            return fallback
        return p

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> VideoSample:
        entry = self.samples[idx]
        if entry.get("raw"):
            return self._load_raw(entry)
        else:
            return self._load_preprocessed(entry)

    def _load_preprocessed(self, entry: dict) -> VideoSample:
        raw_jp = entry.get("json_path") or str(Path(entry.get("sample_dir", ".")) / "sample.json")
        json_path = self._resolve_path(raw_jp)
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        raw_fd = data.get("frames_dir", str(json_path.parent / "frames"))
        frames_dir = self._resolve_path(raw_fd, fallback=json_path.parent / "frames")
        frames = self._load_frame_images(frames_dir)

        n = len(frames)
        cond = max(1, min(int(n * self.conditioning_ratio), n - 1))

        gt_attrs = self._convert_attributes(data.get("attribute_gt")) if data.get("attribute_gt") else None
        gt_sgs = self._convert_scene_graphs(data.get("scene_graphs", [])) if data.get("scene_graphs") else None
        gt_events = data.get("collision_events", [])

        meta = data.get("meta", {})
        scene_idx = meta.get("scene_index", entry.get("scene_index", "?"))

        return VideoSample(
            video_id=f"clevrer_scene_{scene_idx}",
            frames=frames,
            conditioning_frames=cond,
            gt_attributes=gt_attrs,
            gt_scene_graphs=gt_sgs,
            gt_events=gt_events,
            metadata={"dataset": "clevrer", "split": self.split, **meta},
        )

    def _load_raw(self, entry: dict) -> VideoSample:
        """Load from raw annotation JSON + video file."""
        import cv2

        ann_path = Path(entry["annotation_path"])
        with open(ann_path, "r", encoding="utf-8") as f:
            ann = json.load(f)

        scene_idx = ann.get("scene_index", entry.get("scene_index", 0))
        video_name = ann.get("video_filename", f"video_{scene_idx:05d}.mp4")

        video_path = self._find_video(scene_idx, video_name)
        frames = []
        if video_path and video_path.exists():
            cap = cv2.VideoCapture(str(video_path))
            fi = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if fi % 5 == 0:  # sample every 5 frames
                    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                fi += 1
            cap.release()

        if not frames:
            raise FileNotFoundError(f"No frames for scene {scene_idx}")

        n = len(frames)
        cond = max(1, min(int(n * self.conditioning_ratio), n - 1))

        gt_attrs = self._convert_attributes(self._build_attr_from_ann(ann))
        gt_events = [
            {"event": "collision", "frame": c["frame_id"], "objects": c["object_ids"]}
            for c in ann.get("collision", [])
        ]

        return VideoSample(
            video_id=f"clevrer_scene_{scene_idx}",
            frames=frames,
            conditioning_frames=cond,
            gt_attributes=gt_attrs,
            gt_scene_graphs=None,
            gt_events=gt_events,
            metadata={"dataset": "clevrer", "split": self.split, "scene_index": scene_idx, "raw": True},
        )

    def _find_video(self, scene_idx: int, filename: str) -> Optional[Path]:
        folder_start = (scene_idx // 1000) * 1000
        folder_end = folder_start + 1000
        sub = f"video_{folder_start:05d}-{folder_end:05d}"

        candidates = [
            self.root / "videos" / self.split / sub / filename,
            self.root / "videos" / self.split / filename,
        ]
        for c in candidates:
            if c.exists():
                return c
        matches = list((self.root / "videos").rglob(filename))
        return matches[0] if matches else None

    @staticmethod
    def _load_frame_images(frames_dir: Path) -> List[Image.Image]:
        paths = sorted(frames_dir.glob("*.png")) + sorted(frames_dir.glob("*.jpg"))
        if not paths:
            raise FileNotFoundError(f"No frames in {frames_dir}")
        return [Image.open(p).convert("RGB") for p in paths]

    @staticmethod
    def _build_attr_from_ann(ann: dict) -> dict:
        objects = []
        for obj in ann.get("object_property", []):
            mat = obj.get("material", "unknown")
            objects.append({
                "object_id": obj["object_id"],
                "color": obj.get("color", "unknown"),
                "material": mat,
                "shape": obj.get("shape", "unknown"),
                "inferred_physics": MATERIAL_PHYSICS.get(mat, {}),
            })
        return {"objects": objects, "dataset": "CLEVRER", "scene_index": ann.get("scene_index")}

    @staticmethod
    def _convert_attributes(raw_attrs: Optional[dict]) -> Optional[dict]:
        if not raw_attrs:
            return None
        objects = []
        for obj in raw_attrs.get("objects", []):
            phys = obj.get("inferred_physics", {})
            objects.append({
                "object_id": str(obj["object_id"]),
                "visual_description": f"{obj.get('color', '?')} {obj.get('material', '?')} {obj.get('shape', '?')}",
                "attributes": {
                    "material": obj.get("material", "unknown"),
                    "shape": obj.get("shape", "unknown"),
                    "elasticity": phys.get("elasticity", "unknown"),
                    "mass_rank": obj.get("mass_rank"),
                },
                "confidence": 0.8,
            })
        return {"objects": objects, "scene_context": "CLEVRER multi-object collision scene"}

    @staticmethod
    def _convert_scene_graphs(raw_sgs: list) -> list:
        converted = []
        for sg in raw_sgs:
            nodes = []
            for n in sg.get("nodes", []):
                speed = n.get("speed", 0)
                mag = "zero" if speed < 0.1 else "slow" if speed < 1.0 else "medium" if speed < 3.0 else "fast"
                nodes.append({
                    "id": str(n.get("object_id", n.get("id", "?"))),
                    "class": n.get("shape", "object"),
                    "position": {
                        "x": str(round(n["location_3d"][0], 2)) if "location_3d" in n else "?",
                        "y": str(round(n["location_3d"][1], 2)) if "location_3d" in n else "?",
                    },
                    "velocity_direction": n.get("velocity_direction", "stationary"),
                    "velocity_magnitude": mag,
                    "state": "moving" if n.get("is_moving", False) else "stationary",
                    "attributes": {
                        "material": n.get("material"),
                        "color": n.get("color"),
                    },
                    "_location_3d": n.get("location_3d"),
                    "_velocity_3d": n.get("velocity_3d"),
                })

            edges = []
            for e in sg.get("edges", []):
                d = e.get("distance_3d", 999)
                edges.append({
                    "from": str(e["from"]),
                    "to": str(e["to"]),
                    "relation": e.get("proximity", "no_interaction") if d < 1.5 else "no_interaction",
                    "distance": "near" if d < 1.5 else "medium" if d < 3.0 else "far",
                })

            converted.append({
                "frame_id": sg.get("frame_id", 0),
                "nodes": nodes,
                "edges": edges,
                "environment": {
                    "surface": "flat ground",
                    "friction_level": "low",
                    "gravity_direction": "downward",
                    "boundaries": [],
                },
            })
        return converted
