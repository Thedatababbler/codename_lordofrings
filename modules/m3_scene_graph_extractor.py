"""
Module M3 — Scene Graph Extraction from multi-frame context + Attribute Injection.

V2 rewrite (reverted from V3):
  - VLM directly outputs velocity_direction (visual guess, ~67% accuracy).
  - VLM outputs position_norm for the current (last) frame only.
  - speed_norm is estimated from VLM's qualitative velocity_magnitude.
  - No position_norm_first, no direction override, no directional correction.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image

from .model_backends import VLMBackend, create_vlm_backend, extract_json

logger = logging.getLogger(__name__)

_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "scene_graph_extraction.txt"

DEFAULT_CONTEXT_FRAMES = 5

MAGNITUDE_TO_SPEED = {
    "fast": 0.05,
    "medium": 0.025,
    "slow": 0.01,
    "zero": 0.0,
}


class SceneGraphExtractor:
    """
    M3: Extract a structured SceneGraph from multiple recent frames.

    The VLM outputs position_norm, velocity_direction, velocity_magnitude,
    and state for each object. speed_norm is derived from the qualitative
    velocity_magnitude using a fixed mapping.
    """

    def __init__(
        self,
        vlm_cfg: dict,
        num_context_frames: int = DEFAULT_CONTEXT_FRAMES,
    ):
        self.vlm: VLMBackend = create_vlm_backend(vlm_cfg)
        self.prompt_template = _PROMPT_PATH.read_text(encoding="utf-8")
        self.num_context_frames = num_context_frames

    def extract(
        self,
        frames: Sequence[Image.Image],
        attribute_db: Dict[str, Any],
        frame_id: int = 0,
    ) -> Dict[str, Any]:
        """
        Args:
            frames: Recent video frames. Last element is the current frame.
            attribute_db: Output of M1 (physical attributes).
            frame_id: Numeric id of the current (last) frame.
        Returns:
            scene_graph dict.
        """
        if isinstance(frames, Image.Image):
            frames = [frames]

        attr_summary = self._summarize_attributes(attribute_db)
        prompt = self.prompt_template.replace("{attribute_db_summary}", attr_summary)
        n = len(frames)
        prompt = prompt.replace("{num_context_frames}", str(n))
        prompt = prompt.replace("{current_frame_index}", str(n))

        raw_output = self.vlm.generate(text_prompt=prompt, images=list(frames))
        scene_graph = extract_json(raw_output)

        scene_graph.setdefault("frame_id", frame_id)

        self._estimate_speed_from_magnitude(scene_graph)

        self._inject_attributes(scene_graph, attribute_db)

        logger.info(
            "M3: Extracted scene graph for frame %d (%d context imgs) — %d nodes, %d edges.",
            frame_id,
            n,
            len(scene_graph.get("nodes", [])),
            len(scene_graph.get("edges", [])),
        )
        return scene_graph

    # ── Speed estimation from qualitative magnitude ──────────────────────

    @staticmethod
    def _estimate_speed_from_magnitude(scene_graph: Dict[str, Any]) -> None:
        """Convert VLM's qualitative velocity_magnitude to a numeric speed_norm."""
        for node in scene_graph.get("nodes", []):
            mag = node.get("velocity_magnitude", "zero").lower().strip()
            node["speed_norm"] = MAGNITUDE_TO_SPEED.get(mag, 0.0)

    # ── Attribute helpers ────────────────────────────────────────────────

    @staticmethod
    def _summarize_attributes(attribute_db: Dict[str, Any]) -> str:
        """Create a compact text summary of the AttributeDB for prompt injection."""
        lines = []
        for obj in attribute_db.get("objects", []):
            attrs = obj.get("attributes", {})
            line = (
                f"- {obj['object_id']}: {obj.get('visual_description', 'N/A')} | "
                f"mass_rank={attrs.get('mass_rank', '?')}, "
                f"material={attrs.get('material', '?')}, "
                f"elasticity={attrs.get('elasticity', '?')}, "
                f"mass_relative={attrs.get('mass_relative', '?')}"
            )
            lines.append(line)
        return "\n".join(lines) if lines else "No prior attribute data available."

    @staticmethod
    def _inject_attributes(
        scene_graph: Dict[str, Any],
        attribute_db: Dict[str, Any],
    ) -> None:
        """Merge known physical attributes from AttributeDB into SceneGraph nodes."""
        attr_map = {
            obj["object_id"]: obj.get("attributes", {})
            for obj in attribute_db.get("objects", [])
        }
        for node in scene_graph.get("nodes", []):
            nid = node.get("id", "")
            if nid in attr_map:
                existing = node.get("attributes", {})
                existing.update(attr_map[nid])
                node["attributes"] = existing
