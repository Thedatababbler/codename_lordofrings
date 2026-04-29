"""
CoPhy dataset loader — reads preprocessed data produced by scripts/preprocess_cophy.py.

Expected processed layout:
    processed/cophy/
    ├── index.json
    ├── ballsCF/
    │   ├── 3/
    │   │   ├── 00000/
    │   │   │   ├── frames/          # extracted PNGs
    │   │   │   └── sample.json      # unified GT
    │   │   └── ...
    │   └── 4/ ...
    └── collisionCF/ ...

Alternatively works with raw CoPhy directories (rgb.mp4 + states.npy + confounders.npy)
by falling back to on-the-fly loading.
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


@register_loader("cophy")
class CoPhyLoader(DatasetLoader):

    dataset_name = "cophy"

    def __init__(
        self,
        root: str,
        split: str = "test",
        scenario: str = "ballsCF",
        conditioning_ratio: float = 0.5,
        **kwargs,
    ):
        super().__init__(root, split)
        self.scenario = scenario
        self.conditioning_ratio = conditioning_ratio

        # Try to load from index.json (preprocessed)
        self.samples: List[Dict[str, Any]] = []
        index_path = self.root / "index.json"
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                all_entries = json.load(f)
            self.samples = [
                e for e in all_entries
                if scenario.lower() in e.get("scenario", "").lower()
            ]
            logger.info("CoPhy [%s/%s]: loaded %d entries from index.", scenario, split, len(self.samples))
        else:
            self._discover_samples()

    def _discover_samples(self):
        """Walk the directory tree and find sample.json or raw CoPhy samples."""
        # Preprocessed layout
        for p in sorted(self.root.rglob("sample.json")):
            if self.scenario.lower() in str(p).lower():
                self.samples.append({"json_path": str(p), "sample_dir": str(p.parent)})

        # Raw layout: look for confounders.npy
        if not self.samples:
            for p in sorted(self.root.rglob("confounders.npy")):
                if self.scenario.lower() in str(p).lower():
                    self.samples.append({"sample_dir": str(p.parent), "raw": True})

        logger.info("CoPhy [%s]: discovered %d samples.", self.scenario, len(self.samples))

    def _resolve_path(self, raw: str, fallback: Path | None = None) -> Path:
        """Resolve a path that may be absolute, root-relative, or CWD-relative."""
        p = Path(raw)
        if p.is_absolute() and p.exists():
            return p
        # Try as-is (CWD-relative — how the index was generated)
        if p.exists():
            return p.resolve()
        # Try relative to root
        candidate = self.root / p
        if candidate.exists():
            return candidate
        # Try extracting the sub-path from root (avoid double-join)
        try:
            rel = p.relative_to(self.root)
            candidate2 = self.root / rel
            if candidate2.exists():
                return candidate2
        except ValueError:
            pass
        if fallback and fallback.exists():
            return fallback
        return p  # Return as-is; caller will get FileNotFoundError

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> VideoSample:
        entry = self.samples[idx]

        if "json_path" in entry and not entry.get("raw"):
            return self._load_preprocessed(entry)
        else:
            return self._load_raw(entry)

    def _load_preprocessed(self, entry: dict) -> VideoSample:
        raw_jp = entry.get("json_path") or str(Path(entry.get("sample_dir", ".")) / "sample.json")
        json_path = self._resolve_path(raw_jp)
        with open(json_path, "r", encoding="utf-8") as f:
            sample_data = json.load(f)

        raw_fd = sample_data.get("frames_dir", str(json_path.parent / "frames"))
        frames_dir = self._resolve_path(raw_fd, fallback=json_path.parent / "frames")
        frames = self._load_frame_images(frames_dir)

        n = len(frames)
        cond = int(n * self.conditioning_ratio)
        cond = max(1, min(cond, n - 1))

        gt_attrs = sample_data.get("attribute_gt")
        gt_sgs_ab = sample_data.get("scene_graphs_ab", [])
        gt_events = sample_data.get("collision_events", [])

        # Convert scene graphs to our pipeline format
        gt_sgs_converted = self._convert_scene_graphs(gt_sgs_ab) if gt_sgs_ab else None

        return VideoSample(
            video_id=f"cophy_{self.scenario}_{sample_data.get('meta', {}).get('sample_id', json_path.parent.name)}",
            frames=frames,
            conditioning_frames=cond,
            gt_attributes=self._convert_attributes(gt_attrs) if gt_attrs else None,
            gt_scene_graphs=gt_sgs_converted,
            gt_events=gt_events,
            metadata={
                "dataset": "cophy",
                "scenario": self.scenario,
                "sample_data": sample_data.get("meta", {}),
            },
        )

    def _load_raw(self, entry: dict) -> VideoSample:
        """Load from raw CoPhy directory (on-the-fly)."""
        import cv2

        sample_dir = Path(entry["sample_dir"])
        video_path = sample_dir / "ab" / "rgb.mp4"

        frames = []
        if video_path.exists():
            cap = cv2.VideoCapture(str(video_path))
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            cap.release()

        if not frames:
            raise FileNotFoundError(f"No frames from {video_path}")

        n = len(frames)
        cond = max(1, int(n * self.conditioning_ratio))

        # Load GT if available
        gt_attrs = None
        conf_path = sample_dir / "confounders.npy"
        if conf_path.exists():
            confounders = np.load(conf_path)
            gt_attrs = self._build_raw_attributes(confounders, sample_dir)

        gt_sgs = None
        states_path = sample_dir / "ab" / "states.npy"
        if states_path.exists():
            states = np.load(states_path)
            gt_sgs = self._build_raw_scene_graphs(states)

        return VideoSample(
            video_id=f"cophy_{self.scenario}_{sample_dir.name}",
            frames=frames,
            conditioning_frames=cond,
            gt_attributes=gt_attrs,
            gt_scene_graphs=gt_sgs,
            metadata={"dataset": "cophy", "scenario": self.scenario, "raw": True},
        )

    @staticmethod
    def _load_frame_images(frames_dir: Path) -> List[Image.Image]:
        paths = sorted(frames_dir.glob("*.png")) + sorted(frames_dir.glob("*.jpg"))
        if not paths:
            raise FileNotFoundError(f"No frames in {frames_dir}")
        return [Image.open(p).convert("RGB") for p in paths]

    @staticmethod
    def _convert_attributes(raw_attrs: dict) -> dict:
        """Convert preprocessed attribute_gt to our AttributeDB schema."""
        objects = []
        for obj in raw_attrs.get("objects", []):
            mass = obj.get("mass")
            elasticity_val = obj.get("restitution", obj.get("friction_or_restitution"))
            if elasticity_val is not None:
                elasticity = "high" if elasticity_val > 0.7 else "medium" if elasticity_val > 0.3 else "low"
            else:
                elasticity = "unknown"

            objects.append({
                "object_id": obj["object_id"],
                "visual_description": f"{obj.get('color', '?')} object",
                "attributes": {
                    "mass_precise": mass,
                    "mass_rank": obj.get("mass_rank"),
                    "elasticity": elasticity,
                    "elasticity_precise": elasticity_val,
                    "material": "simulated",
                    "shape": "sphere",
                },
                "confidence": 1.0,
            })
        return {
            "objects": objects,
            "scene_context": "CoPhy physics simulation",
            "pairwise_mass_relations": raw_attrs.get("pairwise_mass_relations", []),
        }

    # CoPhy 3D → image 2D coordinate mapping.
    # The camera looks top-down: CoPhy +X = image left, CoPhy +Y = image bottom.
    # So we negate both axes to get image-space coordinates.
    _ARENA_HALF = 5.0
    _ARENA_THIRD = _ARENA_HALF / 3.0  # ~1.67

    @classmethod
    def _pos3d_to_image_qualitative(cls, pos_3d: list) -> dict:
        """Convert CoPhy 3D position to qualitative image-space label.

        CoPhy axes → image axes: negate X, negate Y.
        """
        ix = -pos_3d[0]  # image-space X
        iy = -pos_3d[1]  # image-space Y (positive = up in image)

        if ix < -cls._ARENA_THIRD:
            qx = "left"
        elif ix > cls._ARENA_THIRD:
            qx = "right"
        else:
            qx = "center"

        if iy > cls._ARENA_THIRD:
            qy = "top"
        elif iy < -cls._ARENA_THIRD:
            qy = "bottom"
        else:
            qy = "middle"

        return {"x": qx, "y": qy}

    @staticmethod
    def _vel3d_to_image_direction(vel_3d: list) -> str:
        """Convert CoPhy 3D velocity to image-space direction label.

        CoPhy +X → image leftward, CoPhy +Y → image downward.
        """
        vx_img = -vel_3d[0]  # image-space X velocity
        vy_img = -vel_3d[1]  # image-space Y velocity (positive = upward)
        speed = (vx_img ** 2 + vy_img ** 2) ** 0.5
        if speed < 0.05:
            return "stationary"

        dirs = []
        if abs(vx_img) > 0.1:
            dirs.append("rightward" if vx_img > 0 else "leftward")
        if abs(vy_img) > 0.1:
            dirs.append("upward" if vy_img > 0 else "downward")
        return " and ".join(dirs) if dirs else "stationary"

    @classmethod
    def _convert_scene_graphs(cls, raw_sgs: list) -> list:
        """Convert preprocessed scene graphs to our SceneGraph schema."""
        converted = []
        for sg in raw_sgs:
            nodes = []
            for n in sg.get("nodes", []):
                speed = n.get("speed", 0)
                mag = "zero" if speed < 0.05 else "slow" if speed < 0.5 else "medium" if speed < 2.0 else "fast"
                vel = n.get("velocity_3d", [0, 0, 0])

                pos = n.get("position_3d", [0, 0, 0])
                pos_2d = cls._pos3d_to_image_qualitative(pos)
                dir_2d = cls._vel3d_to_image_direction(vel)

                # 3D-space direction (kept for reference)
                dirs_3d = []
                if abs(vel[0]) > 0.1:
                    dirs_3d.append("right" if vel[0] > 0 else "left")
                if abs(vel[1]) > 0.1:
                    dirs_3d.append("forward" if vel[1] > 0 else "backward")
                direction_3d = ", ".join(dirs_3d) if dirs_3d else "stationary"

                nodes.append({
                    "id": n["object_id"],
                    "color": n.get("color", ""),
                    "class": "sphere",
                    "position": pos_2d,
                    "velocity_direction": dir_2d,
                    "velocity_magnitude": mag,
                    "state": "moving" if n.get("is_moving", False) else "stationary",
                    "attributes": {},
                    "_position_3d": pos,
                    "_position_2d_norm": {"x": round(-pos[0], 3), "y": round(-pos[1], 3)},
                    "_velocity_3d": vel,
                    "_velocity_direction_3d": direction_3d,
                    "_speed": speed,
                })

            edges = []
            for e in sg.get("edges", []):
                d = e.get("distance_3d", 999)
                dist = "near" if d < 0.5 else "medium" if d < 2.0 else "far"
                edges.append({
                    "from": e["from"],
                    "to": e["to"],
                    "relation": e.get("relation", "no_interaction"),
                    "distance": dist,
                    "_distance_3d": d,
                })

            converted.append({
                "frame_id": sg.get("frame_idx", 0),
                "nodes": nodes,
                "edges": edges,
                "environment": {
                    "surface": "simulated arena",
                    "friction_level": "low",
                    "gravity_direction": "downward",
                    "boundaries": ["walls"],
                },
            })
        return converted

    @staticmethod
    def _build_raw_attributes(confounders: np.ndarray, sample_dir: Path) -> dict:
        import ast as _ast

        colors_path = None
        for cname in ("COLORS.txt", "colors.txt"):
            for base in (sample_dir, sample_dir / "ab"):
                cp = base / cname
                if cp.exists():
                    colors_path = cp
                    break
            if colors_path:
                break

        colors = []
        if colors_path and colors_path.exists():
            raw_text = colors_path.read_text().strip()
            if raw_text.startswith("["):
                colors = _ast.literal_eval(raw_text)
            else:
                colors = [l.strip() for l in raw_text.splitlines() if l.strip()]

        if confounders.ndim == 1:
            confounders = confounders.reshape(-1, 1)
        masses = confounders[:, 0]
        ranks = (np.argsort(np.argsort(masses)) + 1).tolist()
        objects = []
        for i in range(len(masses)):
            objects.append({
                "object_id": f"obj_{i}",
                "visual_description": f"{colors[i] if i < len(colors) else '?'} sphere",
                "attributes": {
                    "mass_precise": float(masses[i]),
                    "mass_rank": ranks[i],
                    "elasticity_precise": float(confounders[i, 1]) if confounders.shape[1] > 1 else None,
                },
                "confidence": 1.0,
            })
        return {"objects": objects, "scene_context": "CoPhy simulation"}

    @classmethod
    def _build_raw_scene_graphs(cls, states: np.ndarray) -> list:
        T, K, _ = states.shape
        sgs = []
        for t in range(T):
            nodes = []
            for k in range(K):
                vel = states[t, k, 7:10].tolist()
                speed = float(np.linalg.norm(vel))
                pos = states[t, k, 0:3].tolist()
                mag = "zero" if speed < 0.05 else "slow" if speed < 0.5 else "medium" if speed < 2.0 else "fast"

                pos_2d = cls._pos3d_to_image_qualitative(pos)
                dir_2d = cls._vel3d_to_image_direction(vel)

                nodes.append({
                    "id": f"obj_{k}",
                    "class": "sphere",
                    "position": pos_2d,
                    "velocity_direction": dir_2d,
                    "velocity_magnitude": mag,
                    "state": "moving" if speed > 0.05 else "stationary",
                    "_position_3d": pos,
                    "_position_2d_norm": {"x": round(-pos[0], 3), "y": round(-pos[1], 3)},
                    "_velocity_3d": vel,
                    "_speed": speed,
                })
            sgs.append({"frame_id": t, "nodes": nodes, "edges": [], "environment": {}})
        return sgs
