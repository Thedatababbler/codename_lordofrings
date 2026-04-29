"""
Unified dataset interface for the LLM Rule World Model.

Every dataset loader must produce ``VideoSample`` objects that the pipeline
consumes.  Ground-truth fields (gt_attributes, gt_scene_graphs, …) are
optional — they are only present when the dataset provides annotations.

Usage:
    loader = load_dataset("cophy", root="/data/cophy", split="test")
    for sample in loader:
        rollout.run(sample.frames, ...)
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from PIL import Image


@dataclass
class VideoSample:
    """One video sample consumed by the rollout pipeline.

    Required
    --------
    video_id : str
        Unique identifier (e.g. "cophy_ball_0042").
    frames : List[Image.Image]
        All video frames in chronological order (PIL RGB).
    conditioning_frames : int
        Number of leading frames to use as history (conditioning).
        ``frames[:conditioning_frames]`` → history
        ``frames[conditioning_frames:]``  → ground-truth future (for eval)

    Optional (ground-truth annotations)
    ------------------------------------
    gt_attributes : dict | None
        Ground-truth physical attributes (mass, elasticity, …).
        Schema depends on dataset (CoPhy has precise floats; others may not).
    gt_scene_graphs : List[dict] | None
        Per-frame ground-truth scene graphs (object positions, velocities, …).
    gt_events : List[dict] | None
        Annotated physical events (collisions, bounces, …) with timestamps.
    metadata : dict
        Arbitrary extra info (scenario name, camera params, …).
    """

    video_id: str
    frames: List[Image.Image]
    conditioning_frames: int

    gt_attributes: Optional[Dict[str, Any]] = None
    gt_scene_graphs: Optional[List[Dict[str, Any]]] = None
    gt_events: Optional[List[Dict[str, Any]]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def history_frames(self) -> List[Image.Image]:
        return self.frames[: self.conditioning_frames]

    @property
    def future_frames(self) -> List[Image.Image]:
        return self.frames[self.conditioning_frames :]

    @property
    def num_future_frames(self) -> int:
        return len(self.frames) - self.conditioning_frames


class DatasetLoader(abc.ABC):
    """Abstract base for all dataset loaders."""

    def __init__(self, root: str, split: str = "test", **kwargs):
        self.root = Path(root)
        self.split = split
        if not self.root.exists():
            raise FileNotFoundError(
                f"Dataset root not found: {self.root}. "
                "Please download the dataset first."
            )

    @abc.abstractmethod
    def __len__(self) -> int:
        ...

    @abc.abstractmethod
    def __getitem__(self, idx: int) -> VideoSample:
        ...

    def __iter__(self) -> Iterator[VideoSample]:
        for i in range(len(self)):
            yield self[i]

    @property
    @abc.abstractmethod
    def dataset_name(self) -> str:
        ...


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_REGISTRY: Dict[str, type] = {}


def register_loader(name: str):
    """Decorator to register a DatasetLoader subclass."""
    def wrapper(cls):
        _REGISTRY[name.lower()] = cls
        return cls
    return wrapper


def load_dataset(name: str, root: str, split: str = "test", **kwargs) -> DatasetLoader:
    """Instantiate a dataset loader by name.

    Args:
        name:  "cophy" | "clevrer" | "physion" | "intphys" | "generic" | …
        root:  Path to the dataset root directory.
        split: "train" | "val" | "test".

    Returns:
        A DatasetLoader yielding VideoSample objects.
    """
    key = name.lower()
    if key not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "(none registered)"
        raise ValueError(
            f"Unknown dataset '{name}'. Available: {available}"
        )
    return _REGISTRY[key](root=root, split=split, **kwargs)
