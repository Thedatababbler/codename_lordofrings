"""
Generic dataset loader.

Handles two common layouts:
  1. A flat directory of frame images (PNG/JPG).
  2. A directory of video files (MP4/AVI/MOV), each treated as one sample.

Also serves as a catch-all for custom / self-built datasets (RealPhys, etc.).

Directory layout — frame images:
    my_dataset/
    ├── scene_001/
    │   ├── 0000.png
    │   ├── 0001.png
    │   └── ...
    ├── scene_002/
    │   └── ...
    └── ...

Directory layout — video files:
    my_dataset/
    ├── video_001.mp4
    ├── video_002.mp4
    └── ...
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from .base import DatasetLoader, VideoSample, register_loader

logger = logging.getLogger(__name__)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _extract_video_frames(path: Path, max_frames: int = 200) -> List[Image.Image]:
    import cv2
    cap = cv2.VideoCapture(str(path))
    frames = []
    while cap.isOpened() and len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


@register_loader("generic")
class GenericVideoLoader(DatasetLoader):
    """
    Loader that auto-detects directory structure.

    Works with:
      - A folder of sub-folders, each containing frame images → one sample per sub-folder.
      - A folder of video files → one sample per video.
      - A single folder of images → one sample total.
    """

    dataset_name = "generic"

    def __init__(
        self,
        root: str,
        split: str = "test",
        conditioning_frames: int = 10,
        max_video_frames: int = 200,
        **kwargs,
    ):
        super().__init__(root, split)
        self.conditioning_frames = conditioning_frames
        self.max_video_frames = max_video_frames

        # Try split sub-directory first
        split_root = self.root / split if (self.root / split).is_dir() else self.root

        self.entries: List[Dict[str, Any]] = []
        self._detect_layout(split_root)

        logger.info(
            "GenericLoader [%s]: detected %d sample(s) from %s.",
            split, len(self.entries), split_root,
        )

    def _detect_layout(self, base: Path) -> None:
        # Check for video files at top level
        video_files = sorted(f for f in base.iterdir() if f.is_file() and f.suffix.lower() in _VIDEO_EXTS)
        if video_files:
            for vf in video_files:
                self.entries.append({"type": "video", "path": vf})
            return

        # Check for sub-directories with frames
        subdirs = sorted(d for d in base.iterdir() if d.is_dir())
        if subdirs:
            for sd in subdirs:
                img_files = [f for f in sd.iterdir() if f.suffix.lower() in _IMAGE_EXTS]
                if img_files:
                    self.entries.append({"type": "frame_dir", "path": sd})
            if self.entries:
                return

        # Fallback: treat the whole directory as one sample
        img_files = [f for f in base.iterdir() if f.suffix.lower() in _IMAGE_EXTS]
        if img_files:
            self.entries.append({"type": "frame_dir", "path": base})

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> VideoSample:
        entry = self.entries[idx]

        if entry["type"] == "video":
            frames = _extract_video_frames(entry["path"], self.max_video_frames)
            vid = entry["path"].stem
        else:
            frames = self._load_frames(entry["path"])
            vid = entry["path"].name

        return VideoSample(
            video_id=f"generic_{vid}",
            frames=frames,
            conditioning_frames=min(self.conditioning_frames, len(frames) - 1),
            metadata={
                "dataset": "generic",
                "source": str(entry["path"]),
            },
        )

    @staticmethod
    def _load_frames(frame_dir: Path) -> List[Image.Image]:
        paths = sorted(
            f for f in frame_dir.iterdir() if f.suffix.lower() in _IMAGE_EXTS
        )
        if not paths:
            raise FileNotFoundError(f"No image frames found in {frame_dir}")
        return [Image.open(p).convert("RGB") for p in paths]
