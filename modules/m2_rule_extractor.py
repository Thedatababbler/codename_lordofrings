"""
Module M2 — Commonsense Rule Extraction (historical frames → RuleDB).

Two rule sources:
  1. Universal (pre-defined) physics rules — loaded from rule_templates/
  2. Scene-induced rules — extracted from video by the VLM
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from .model_backends import VLMBackend, create_vlm_backend, extract_json

logger = logging.getLogger(__name__)

_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "scene_rule_extraction.txt"
_UNIVERSAL_RULES_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "rule_templates" / "universal_physics_rules.json"
)


class SceneRuleExtractor:
    """
    M2: Extract physics rules combining universal priors and scene-induced observations.

    Input:  list of PIL Images (all video frames) + AttributeDB
    Output: RuleDB (dict)
    """

    def __init__(self, vlm_cfg: dict):
        """
        Args:
            vlm_cfg: The ``vlm`` section of model_config.yaml.
        """
        self.vlm: VLMBackend = create_vlm_backend(vlm_cfg)
        self.prompt_template = _PROMPT_PATH.read_text(encoding="utf-8")

    def extract_rules(
        self,
        frames: List[Image.Image],
        attribute_db: Dict[str, Any],
        sample_interval: int = 5,
    ) -> Dict[str, Any]:
        """
        Args:
            frames: All video frames.
            attribute_db: Output of M1.
            sample_interval: Sub-sample interval.
        Returns:
            rule_db conforming to ``rule_db_schema.json``.
        """
        universal_rules = self._load_universal_rules()

        sampled = frames[::sample_interval]
        logger.info(
            "M2: Extracting scene rules from %d sampled frames.", len(sampled),
        )

        prompt = self.prompt_template.replace("{N}", str(len(sampled)))
        raw_output = self.vlm.generate(text_prompt=prompt, images=sampled)
        scene_rules_raw = extract_json(raw_output)

        scene_rules = scene_rules_raw.get("scene_rules", [])
        for rule in scene_rules:
            rule.setdefault("rule_id", f"S{scene_rules.index(rule)+1:03d}")

        rule_db: Dict[str, Any] = {
            "universal_rules": universal_rules,
            "scene_specific_rules": scene_rules,
        }

        logger.info(
            "M2: RuleDB ready — %d universal + %d scene-specific rules.",
            len(universal_rules), len(scene_rules),
        )
        return rule_db

    @staticmethod
    def _load_universal_rules() -> List[Dict[str, Any]]:
        with open(_UNIVERSAL_RULES_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("universal_rules", [])
