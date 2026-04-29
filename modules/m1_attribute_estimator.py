"""
Module M1 — VLM Physical Attribute Estimation (from historical frames).

Estimates qualitative / relative-order physical attributes for each object
observed across video frames, producing an AttributeDB.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from .model_backends import VLMBackend, create_vlm_backend, extract_json

logger = logging.getLogger(__name__)

_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "attribute_estimation.txt"


class PhysicalAttributeEstimator:
    """
    M1: Estimate physical attributes from historical video frames using a VLM.

    Input:  list of PIL Images (all video frames)
    Output: AttributeDB (dict)
    """

    def __init__(self, vlm_cfg: dict):
        """
        Args:
            vlm_cfg: The ``vlm`` section of model_config.yaml.
        """
        self.vlm: VLMBackend = create_vlm_backend(vlm_cfg)
        self.prompt_template = _PROMPT_PATH.read_text(encoding="utf-8")

    def estimate_attributes(
        self,
        frames: List[Image.Image],
        sample_interval: int = 5,
    ) -> Dict[str, Any]:
        """
        Args:
            frames: All video frames (PIL Images, chronological order).
            sample_interval: Sub-sample every N frames to keep context manageable.
        Returns:
            attribute_db dict conforming to ``attribute_db_schema.json``.
        """
        sampled = frames[::sample_interval]
        logger.info(
            "M1: Estimating attributes from %d sampled frames (out of %d total).",
            len(sampled), len(frames),
        )

        prompt = self.prompt_template.replace("{N}", str(len(sampled)))
        raw_output = self.vlm.generate(text_prompt=prompt, images=sampled)

        attribute_db = extract_json(raw_output)
        if not attribute_db.get("objects"):
            logger.warning("M1: VLM returned no objects; attribute_db may be empty.")

        return attribute_db

    def update_with_new_frames(
        self,
        current_db: Dict[str, Any],
        new_frames: List[Image.Image],
    ) -> Dict[str, Any]:
        """Incrementally refine the attribute database with newly generated frames."""
        delta = self.estimate_attributes(new_frames, sample_interval=1)
        merged = self._merge(current_db, delta)
        return merged

    @staticmethod
    def _merge(base: Dict[str, Any], delta: Dict[str, Any]) -> Dict[str, Any]:
        """Merge a delta AttributeDB into the base, preferring higher confidence."""
        base_map = {obj["object_id"]: obj for obj in base.get("objects", [])}
        for obj in delta.get("objects", []):
            oid = obj["object_id"]
            if oid not in base_map or obj.get("confidence", 0) > base_map[oid].get("confidence", 0):
                base_map[oid] = obj
        base["objects"] = list(base_map.values())
        return base
