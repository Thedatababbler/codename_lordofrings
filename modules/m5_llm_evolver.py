"""
Module M5 — LLM Rule-based Scene Graph Evolution (core reasoning step).

Given the current SceneGraph, RuleDB, and immediate events, uses an LLM to
predict the next-frame SceneGraph through chain-of-thought physics reasoning.

Supports two modes:
  - ``evolve()``: single-step evolution (frame t → t+1).
  - ``multi_step_evolve()``: predict a full N-step trajectory in one LLM call
    (frame t → t+1, t+2, ..., t+N).  Enables parallel frame generation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .model_backends import LLMBackend, create_llm_backend, extract_json

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
_PROMPT_PATH = _PROMPTS_DIR / "llm_evolution.txt"
_MULTI_STEP_PROMPT_PATH = _PROMPTS_DIR / "llm_multi_step_evolution.txt"

_SYSTEM_MESSAGE = (
    "You are a physics reasoning expert who strictly follows physical laws. "
    "Your output MUST be valid JSON."
)


class LLMSceneGraphEvolver:
    """
    M5: Evolve a SceneGraph using LLM reasoning.

    Input:  SceneGraph_t, RuleDB, immediate events
    Output: SceneGraph_{t+1} (single step) or [SG_{t+1}, ..., SG_{t+N}] (multi-step)
    """

    def __init__(self, llm_cfg: dict):
        self.llm: LLMBackend = create_llm_backend(llm_cfg)
        self.prompt_template = _PROMPT_PATH.read_text(encoding="utf-8")
        if _MULTI_STEP_PROMPT_PATH.exists():
            self.multi_step_prompt_template = (
                _MULTI_STEP_PROMPT_PATH.read_text(encoding="utf-8")
            )
        else:
            self.multi_step_prompt_template = ""

    # ------------------------------------------------------------------
    # Single-step evolution (legacy)
    # ------------------------------------------------------------------

    def evolve(
        self,
        scene_graph_t: Dict[str, Any],
        rule_db: Dict[str, Any],
        immediate_events: Dict[str, Any],
        frame_t: int,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
        prompt = self.prompt_template.format(
            t=frame_t,
            t_next=frame_t + 1,
            scene_graph_json=json.dumps(scene_graph_t, ensure_ascii=False, indent=2),
            universal_rules=json.dumps(
                rule_db.get("universal_rules", []), ensure_ascii=False, indent=2
            ),
            scene_specific_rules=json.dumps(
                rule_db.get("scene_specific_rules", []), ensure_ascii=False, indent=2
            ),
            immediate_events=json.dumps(immediate_events, ensure_ascii=False, indent=2),
        )

        messages = [
            {"role": "system", "content": _SYSTEM_MESSAGE},
            {"role": "user", "content": prompt},
        ]

        raw_output = self.llm.generate(messages=messages, json_mode=True)
        result = extract_json(raw_output)

        next_sg = result.get("next_scene_graph", {})
        reasoning = result.get("reasoning", {})
        text_desc = result.get("text_description", "")

        if not next_sg.get("nodes"):
            logger.warning("M5: LLM returned empty next scene graph; falling back to current.")
            next_sg = scene_graph_t.copy()
            next_sg["frame_id"] = frame_t + 1

        logger.info(
            "M5: Evolved frame %d → %d | %d rules selected | %d key changes.",
            frame_t, frame_t + 1,
            len(reasoning.get("selected_rules", [])),
            len(reasoning.get("key_changes", [])),
        )

        return next_sg, reasoning, text_desc

    # ------------------------------------------------------------------
    # Multi-step trajectory evolution (N steps in one LLM call)
    # ------------------------------------------------------------------

    def multi_step_evolve(
        self,
        scene_graph_t: Dict[str, Any],
        rule_db: Dict[str, Any],
        immediate_events: Dict[str, Any],
        frame_t: int,
        num_steps: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Predict a full N-step trajectory in a single LLM call.

        Returns:
            (trajectory, reasoning)
            trajectory: list of N scene graphs [SG_{t+1}, ..., SG_{t+N}]
            reasoning: the LLM's chain-of-thought reasoning dict
        """
        if not self.multi_step_prompt_template:
            return self._fallback_sequential(
                scene_graph_t, rule_db, immediate_events, frame_t, num_steps,
            )

        t_start = frame_t + 1
        t_end = frame_t + num_steps
        prompt = self.multi_step_prompt_template.format(
            t=frame_t,
            num_steps=num_steps,
            t_start=t_start,
            t_end=t_end,
            t_next_example=min(t_start + 1, t_end),
            scene_graph_json=json.dumps(scene_graph_t, ensure_ascii=False, indent=2),
            universal_rules=json.dumps(
                rule_db.get("universal_rules", []), ensure_ascii=False, indent=2
            ),
            scene_specific_rules=json.dumps(
                rule_db.get("scene_specific_rules", []), ensure_ascii=False, indent=2
            ),
            immediate_events=json.dumps(immediate_events, ensure_ascii=False, indent=2),
        )

        messages = [
            {"role": "system", "content": _SYSTEM_MESSAGE},
            {"role": "user", "content": prompt},
        ]

        logger.info(
            "M5: multi-step evolve frame %d → %d–%d (%d steps)...",
            frame_t, t_start, t_end, num_steps,
        )

        raw_output = self.llm.generate(messages=messages, json_mode=True)
        result = extract_json(raw_output)

        trajectory = result.get("trajectory", [])
        reasoning = result.get("reasoning", {})

        if len(trajectory) < num_steps:
            logger.warning(
                "M5: LLM returned %d/%d trajectory steps; padding with copies.",
                len(trajectory), num_steps,
            )
            last_sg = trajectory[-1] if trajectory else scene_graph_t.copy()
            while len(trajectory) < num_steps:
                padded = json.loads(json.dumps(last_sg))
                padded["frame_id"] = frame_t + len(trajectory) + 1
                trajectory.append(padded)

        for i, sg in enumerate(trajectory):
            if not sg.get("nodes"):
                logger.warning(
                    "M5: trajectory step %d has empty nodes; copying from input.",
                    i,
                )
                trajectory[i] = json.loads(json.dumps(scene_graph_t))
                trajectory[i]["frame_id"] = frame_t + i + 1

        logger.info(
            "M5: trajectory planned — %d steps, %d rules selected.",
            len(trajectory),
            len(reasoning.get("selected_rules", [])),
        )
        for i, sg in enumerate(trajectory):
            nodes_summary = [
                (n.get("id", "?"), n.get("position", {}), n.get("state", "?"))
                for n in sg.get("nodes", [])
            ]
            logger.info("  step %d (frame %d): %s", i, sg.get("frame_id", "?"), nodes_summary)

        return trajectory, reasoning

    def _fallback_sequential(
        self,
        scene_graph_t: Dict[str, Any],
        rule_db: Dict[str, Any],
        immediate_events: Dict[str, Any],
        frame_t: int,
        num_steps: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Fallback: call single-step evolve() N times sequentially."""
        logger.warning("M5: multi-step prompt not found; using sequential fallback.")
        trajectory = []
        sg = scene_graph_t
        all_reasoning = {"steps": []}
        for k in range(num_steps):
            sg_next, reasoning, _ = self.evolve(
                sg, rule_db, immediate_events, frame_t + k,
            )
            trajectory.append(sg_next)
            all_reasoning["steps"].append(reasoning)
            sg = sg_next
        return trajectory, all_reasoning
