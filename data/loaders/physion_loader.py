"""
Physion dataset loader.

Physion directory layout (expected):
    physion/
    ├── scenarios/
    │   ├── dominoes/
    │   │   ├── test/
    │   │   │   ├── 00000/
    │   │   │   │   ├── frames/  (or .hdf5)
    │   │   │   │   └── metadata.json
    │   │   │   └── ...
    │   │   └── ...
    │   ├── collision/
    │   ├── towers/
    │   ├── roll/
    │   ├── contain/
    │   ├── drop/
    │   ├── link/
    │   └── drape/
    └── labels/
        ├── dominoes_test.json   # {video_id: "contact" | "no_contact"}
        └── ...

Physion binary prediction: "will object A contact object B?"
We re-purpose it for scene-graph evaluation by extracting frames + metadata.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from .base import DatasetLoader, VideoSample, register_loader

logger = logging.getLogger(__name__)


@register_loader("physion")
class PhysionLoader(DatasetLoader):
    """Loader for the Physion physics understanding benchmark."""

    dataset_name = "physion"

    SCENARIOS = [
        "dominoes", "collision", "towers", "roll",
        "contain", "drop", "link", "drape",
    ]

    def __init__(
        self,
        root: str,
        split: str = "test",
        scenario: Optional[str] = None,
        conditioning_frames: int = 10,
        **kwargs,
    ):
        super().__init__(root, split)
        self.conditioning_frames = conditioning_frames

        if scenario:
            scenarios = [scenario]
        else:
            scenarios = [s for s in self.SCENARIOS if (self.root / "scenarios" / s).exists()]

        self.samples: List[Dict[str, Any]] = []
        for sc in scenarios:
            sc_dir = self.root / "scenarios" / sc / split
            if not sc_dir.exists():
                continue
            for sample_dir in sorted(sc_dir.iterdir()):
                if sample_dir.is_dir():
                    self.samples.append({
                        "scenario": sc,
                        "path": sample_dir,
                    })

        # Load binary labels if available
        self.labels: Dict[str, str] = {}
        labels_dir = self.root / "labels"
        if labels_dir.exists():
            for lf in labels_dir.glob("*.json"):
                with open(lf, "r", encoding="utf-8") as f:
                    self.labels.update(json.load(f))

        logger.info(
            "Physion [%s]: %d samples across %d scenarios.",
            split, len(self.samples), len(scenarios),
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> VideoSample:
        info = self.samples[idx]
        sample_dir = info["path"]
        scenario = info["scenario"]

        frames = self._load_frames(sample_dir)
        metadata_raw = self._load_metadata(sample_dir)

        vid = f"physion_{scenario}_{sample_dir.name}"
        label = self.labels.get(vid) or self.labels.get(sample_dir.name)

        return VideoSample(
            video_id=vid,
            frames=frames,
            conditioning_frames=min(self.conditioning_frames, len(frames) - 1),
            gt_attributes=None,
            gt_scene_graphs=None,
            gt_events=None,
            metadata={
                "dataset": "physion",
                "scenario": scenario,
                "split": self.split,
                "binary_label": label,
                "raw_metadata": metadata_raw,
            },
        )

    @staticmethod
    def _load_frames(sample_dir: Path) -> List[Image.Image]:
        frames_dir = sample_dir / "frames"
        if not frames_dir.exists():
            frames_dir = sample_dir

        paths = sorted(frames_dir.glob("*.png")) + sorted(frames_dir.glob("*.jpg"))
        if not paths:
            raise FileNotFoundError(f"No frames in {frames_dir}")
        return [Image.open(p).convert("RGB") for p in paths]

    @staticmethod
    def _load_metadata(sample_dir: Path) -> Optional[Dict[str, Any]]:
        for name in ("metadata.json", "meta.json", "info.json"):
            p = sample_dir / name
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
        return None
