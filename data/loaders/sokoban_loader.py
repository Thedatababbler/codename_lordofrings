"""
Sokoban dataset loader — reads preprocessed Boxoban data.

Expected layout:
    processed/sokoban/
    ├── index_train.json
    ├── index_valid.json
    ├── train/
    │   ├── sokoban_000_0000/
    │   │   ├── frames/0000.png ... NNNN.png
    │   │   └── sample.json
    │   └── ...
    └── valid/ ...
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from .base import DatasetLoader, VideoSample, register_loader

logger = logging.getLogger(__name__)


@register_loader("sokoban")
class SokobanLoader(DatasetLoader):

    dataset_name = "sokoban"

    def __init__(
        self,
        root: str,
        split: str = "valid",
        max_samples: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(root, split)
        self.samples: List[Dict[str, Any]] = []

        index_path = self.root / f"index_{split}.json"
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                self.samples = json.load(f)
            logger.info("Sokoban [%s]: loaded %d entries from index.", split, len(self.samples))
        else:
            self._discover_samples()

        if max_samples and len(self.samples) > max_samples:
            self.samples = self.samples[:max_samples]

    def _discover_samples(self):
        split_dir = self.root / self.split
        if not split_dir.exists():
            logger.warning("Sokoban split dir not found: %s", split_dir)
            return
        for p in sorted(split_dir.iterdir()):
            if (p / "sample.json").exists():
                self.samples.append({"sample_dir": str(p), "video_id": p.name})
        logger.info("Sokoban [%s]: discovered %d samples.", self.split, len(self.samples))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> VideoSample:
        entry = self.samples[idx]
        sample_dir = Path(self._resolve_path(entry.get("sample_dir", "")))

        with open(sample_dir / "sample.json", "r", encoding="utf-8") as f:
            data = json.load(f)

        meta = data.get("meta", {})
        frames_dir = sample_dir / "frames"
        frame_paths = sorted(frames_dir.glob("*.png"))
        frames = [Image.open(p).convert("RGB") for p in frame_paths]

        conditioning = meta.get("conditioning_frames", max(1, len(frames) // 3))

        gt_sgs = data.get("scene_graphs", None)
        gt_attrs = data.get("attribute_gt", None)

        gt_events = None
        if gt_sgs:
            gt_events = [
                {
                    "frame_id": sg.get("frame_id", i),
                    "action": sg.get("action_taken", ""),
                    "event": sg.get("event", ""),
                }
                for i, sg in enumerate(gt_sgs)
                if sg.get("event") and sg["event"] not in ("start", "noop", "move")
            ]

        return VideoSample(
            video_id=meta.get("video_id", entry.get("video_id", f"sokoban_{idx}")),
            frames=frames,
            conditioning_frames=conditioning,
            gt_attributes=gt_attrs,
            gt_scene_graphs=gt_sgs,
            gt_events=gt_events,
            metadata={
                "dataset": "sokoban",
                "grid_size": meta.get("grid_size", [10, 10]),
                "num_boxes": meta.get("num_boxes", 4),
                "solution_length": meta.get("solution_length", 0),
                "solved": meta.get("solved", False),
                "actions": meta.get("actions", []),
            },
        )

    def _resolve_path(self, p: str) -> str:
        path = Path(p)
        if path.exists():
            return str(path)
        if path.is_absolute():
            return str(path)
        rel = self.root / p
        if rel.exists():
            return str(rel)
        try:
            rel2 = path.relative_to(self.root)
            candidate = self.root / rel2
            if candidate.exists():
                return str(candidate)
        except ValueError:
            pass
        parts = path.parts
        for i in range(len(parts)):
            candidate = self.root / Path(*parts[i:])
            if candidate.exists():
                return str(candidate)
        split_dir = self.root / self.split / path.name
        if split_dir.exists():
            return str(split_dir)
        return str(self.root / path.name)
