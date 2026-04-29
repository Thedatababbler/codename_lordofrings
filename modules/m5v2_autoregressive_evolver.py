"""
Module M5v2 — Autoregressive LLM Scene Graph Evolution (v2 rewrite).

Key design:
  - Single-step autoregressive: each call predicts ONLY the next frame.
  - LLM directly predicts next-frame position_norm (x, y) + direction.
  - No speed_norm — position displacement is implicit between frames.
  - Full attribute memory: color, mass, material, elasticity passed every step.
  - Full rule memory: M2-extracted rules passed every step for consistency.
  - Code-level physics constraints applied AFTER each LLM prediction:
    collision detection, boundary enforcement, friction.
  - ``rollout()`` chains N single-step predictions with physics post-processing.
"""

from __future__ import annotations

import copy
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .model_backends import LLMBackend, create_llm_backend, extract_json
from .physics_constraints import (
    enforce_all,
    format_events_for_prompt,
)

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
_PROMPT_PATH = _PROMPTS_DIR / "llm_evolution_v3.txt"

_SYSTEM_MSG = (
    "You are a physics world model. Output valid JSON only. "
    "Predict the next-frame position for every object. Show reasoning."
)

# M5v2 needs long JSON + optional chain-of-thought; override backend default per step.
M5V2_STEP_MAX_TOKENS = 12288


class AutoregressiveEvolver:
    """
    M5v2: Single-step autoregressive scene graph evolution.

    Each ``step()`` call:
      1. Formats current SG + attributes + rules + events into LLM prompt.
      2. LLM directly predicts next-frame position_norm + direction.
      3. Code-level physics corrections (collision, boundary, friction).

    ``rollout()`` chains N steps, feeding each corrected SG into the next.
    """

    def __init__(
        self,
        llm_cfg: dict,
        ball_radius: float = 0.06,
        friction: float = 0.98,
    ):
        self.llm: LLMBackend = create_llm_backend(llm_cfg)
        self.prompt_template = _PROMPT_PATH.read_text(encoding="utf-8")
        self.ball_radius = ball_radius
        self.friction = friction

    # ─── Single step ─────────────────────────────────────────────────────

    def step(
        self,
        scene_graph_t: Dict[str, Any],
        rule_db: Dict[str, Any],
        attribute_db: Dict[str, Any],
        physics_events: str,
        frame_t: int,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Predict SG_{t+1} from SG_t.

        Args:
            scene_graph_t: Current scene graph with ``position_norm`` on each node.
            rule_db: Physics rules from M2 (universal + scene-specific).
            attribute_db: Object attributes from M1 (color, mass, material, etc.).
            physics_events: Text description of events from the previous step.
            frame_t: Current frame index.

        Returns:
            (next_sg, info_dict)
        """
        compact_sg = self._compact_sg(scene_graph_t)
        attrs_text = self._format_attributes(attribute_db, scene_graph_t)
        rules_text = self._format_rules(rule_db)

        prompt = self.prompt_template.format(
            t=frame_t,
            t_next=frame_t + 1,
            scene_graph_json=compact_sg,
            attributes_summary=attrs_text,
            physics_rules=rules_text,
            physics_events=(
                f"## Physics events from previous step\n{physics_events}"
                if physics_events
                else "## No physics events detected in the previous step."
            ),
        )

        messages = [
            {"role": "system", "content": _SYSTEM_MSG},
            {"role": "user", "content": prompt},
        ]

        raw = self.llm.generate(
            messages=messages,
            json_mode=True,
            max_tokens=M5V2_STEP_MAX_TOKENS,
        )
        result = extract_json(raw)

        next_sg = result.get("next_scene_graph", {})
        reasoning = result.get("reasoning", {})

        if not next_sg.get("nodes"):
            logger.warning("M5v2: LLM returned empty SG; using kinematic fallback.")
            next_sg = self._kinematic_fallback(scene_graph_t, frame_t + 1)

        next_sg.setdefault("frame_id", frame_t + 1)

        self._propagate_attributes(scene_graph_t, next_sg)

        self._infer_speed_from_displacement(scene_graph_t, next_sg)

        events = enforce_all(next_sg, self.ball_radius, self.friction)

        logger.info(
            "M5v2: frame %d → %d | %d nodes | %d collisions | %d boundary events",
            frame_t, frame_t + 1,
            len(next_sg.get("nodes", [])),
            len(events.get("collisions", [])),
            len(events.get("boundary_events", [])),
        )
        for n in next_sg.get("nodes", []):
            pn = n.get("position_norm", {})
            logger.info(
                "  %s: (%.3f, %.3f) dir=%s state=%s",
                n.get("id", "?"),
                pn.get("x", 0), pn.get("y", 0),
                n.get("velocity_direction", "?"),
                n.get("state", "?"),
            )

        event_text = format_events_for_prompt(events, next_sg)
        return next_sg, {
            "llm_reasoning": reasoning,
            "physics_events": events,
            "event_text": event_text,
        }

    # ─── Multi-step rollout ──────────────────────────────────────────────

    def rollout(
        self,
        scene_graph_t: Dict[str, Any],
        rule_db: Dict[str, Any],
        attribute_db: Dict[str, Any],
        initial_events: str,
        frame_t: int,
        num_steps: int,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Chain N single-step predictions.

        Returns:
            (trajectory, reasoning_log)
        """
        trajectory: List[Dict[str, Any]] = []
        reasoning_log: List[Dict[str, Any]] = []
        current_sg = scene_graph_t
        event_text = initial_events

        for k in range(num_steps):
            logger.info(
                "M5v2: rollout step %d/%d (frame %d → %d)",
                k + 1, num_steps, frame_t + k, frame_t + k + 1,
            )
            next_sg, info = self.step(
                current_sg, rule_db, attribute_db, event_text, frame_t + k,
            )
            trajectory.append(next_sg)
            reasoning_log.append(info)
            current_sg = next_sg
            event_text = info.get("event_text", "")

        return trajectory, reasoning_log

    # ─── Helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _compact_sg(sg: Dict[str, Any]) -> str:
        """Compact SG — position, direction, state for each object."""
        compact = {"frame_id": sg.get("frame_id", 0), "nodes": []}
        for node in sg.get("nodes", []):
            cn = {
                "id": node.get("id"),
                "class": node.get("class", "object"),
                "position_norm": node.get("position_norm", {"x": 0.5, "y": 0.5}),
                "velocity_direction": node.get("velocity_direction", "stationary"),
                "state": node.get("state", "stationary"),
            }
            compact["nodes"].append(cn)
        env = sg.get("environment", {})
        if env:
            compact["environment"] = {
                "surface": env.get("surface", "flat surface"),
                "friction_level": env.get("friction_level", "medium"),
                "boundaries": env.get("boundaries", []),
            }
        return json.dumps(compact, indent=2)

    @staticmethod
    def _format_attributes(attribute_db: Dict[str, Any], sg: Dict[str, Any]) -> str:
        """Format full attribute memory for the prompt."""
        lines: list[str] = []
        sg_nodes = {n.get("id", ""): n for n in sg.get("nodes", [])}

        for obj in attribute_db.get("objects", []):
            oid = obj.get("object_id", "?")
            attrs = obj.get("attributes", {})
            desc = obj.get("visual_description", "")

            parts = [f"- **{oid}**"]
            if desc:
                parts.append(f"appearance: {desc}")

            color = attrs.get("color") or obj.get("color", "")
            if color:
                parts.append(f"color={color}")
            mass = attrs.get("mass_rank") or attrs.get("mass_relative", "")
            if mass:
                parts.append(f"mass={mass}")
            material = attrs.get("material", "")
            if material:
                parts.append(f"material={material}")
            elasticity = attrs.get("elasticity", "")
            if elasticity:
                parts.append(f"elasticity={elasticity}")
            size = attrs.get("size") or attrs.get("radius", "")
            if size:
                parts.append(f"size={size}")

            for k, v in attrs.items():
                if k not in ("color", "mass_rank", "mass_relative", "material",
                             "elasticity", "size", "radius") and v:
                    parts.append(f"{k}={v}")

            lines.append(", ".join(parts))

        return "\n".join(lines) if lines else "No attribute data available."

    @staticmethod
    def _format_rules(rule_db: Dict[str, Any]) -> str:
        """Format all rules as persistent memory."""
        lines: list[str] = []
        for r in rule_db.get("universal_rules", []):
            rid = r.get("rule_id", r.get("name", "?"))
            desc = r.get("description", "")
            lines.append(f"- [{rid}] {desc}")
        for r in rule_db.get("scene_specific_rules", []):
            rid = r.get("rule_id", "?")
            desc = r.get("description", "")
            lines.append(f"- [{rid}] {desc}")
        return "\n".join(lines) if lines else "Standard Newtonian physics apply."

    @staticmethod
    def _infer_speed_from_displacement(
        prev_sg: Dict[str, Any], next_sg: Dict[str, Any]
    ) -> None:
        """Compute speed_norm from position displacement between two frames.

        physics_constraints needs speed_norm for collision/friction calculations.
        Instead of asking LLM to predict it, we derive it from positions.
        """
        prev_map = {}
        for n in prev_sg.get("nodes", []):
            pn = n.get("position_norm", {})
            prev_map[n.get("id", "")] = (
                float(pn.get("x", 0.5)),
                float(pn.get("y", 0.5)),
            )

        for n in next_sg.get("nodes", []):
            nid = n.get("id", "")
            pn = n.get("position_norm", {})
            nx = float(pn.get("x", 0.5))
            ny = float(pn.get("y", 0.5))

            if nid in prev_map:
                px, py = prev_map[nid]
                dx, dy = nx - px, ny - py
                speed = math.sqrt(dx * dx + dy * dy)
                n["speed_norm"] = round(speed, 5)

                if speed > 0.005:
                    ux, uy = dx / speed, dy / speed
                    dirs: list[str] = []
                    if abs(ux) > 0.3:
                        dirs.append("rightward" if ux > 0 else "leftward")
                    if abs(uy) > 0.3:
                        dirs.append("downward" if uy > 0 else "upward")
                    if dirs:
                        n["velocity_direction"] = " and ".join(dirs)
                    if n.get("state") == "stationary":
                        n["state"] = "moving"
                else:
                    n["speed_norm"] = 0.0
            else:
                n["speed_norm"] = 0.0

    @staticmethod
    def _kinematic_fallback(
        sg: Dict[str, Any], next_frame_id: int
    ) -> Dict[str, Any]:
        """Simple fallback: advance positions using current direction heuristic."""
        new_sg = copy.deepcopy(sg)
        new_sg["frame_id"] = next_frame_id
        default_step = 0.02
        for node in new_sg.get("nodes", []):
            d = node.get("velocity_direction", "stationary")
            state = node.get("state", "stationary")
            if d == "stationary" or state == "stationary":
                continue
            pn = node.get("position_norm", {})
            x = float(pn.get("x", 0.5))
            y = float(pn.get("y", 0.5))
            dx, dy = 0.0, 0.0
            dl = d.lower()
            if "right" in dl: dx = 1
            elif "left" in dl: dx = -1
            if "down" in dl: dy = 1
            elif "up" in dl: dy = -1
            mag = math.sqrt(dx * dx + dy * dy)
            if mag > 0:
                dx, dy = dx / mag, dy / mag
            x = max(0.05, min(0.95, x + default_step * dx))
            y = max(0.05, min(0.95, y + default_step * dy))
            node["position_norm"] = {"x": round(x, 4), "y": round(y, 4)}
        return new_sg

    @staticmethod
    def _propagate_attributes(
        src_sg: Dict[str, Any], dst_sg: Dict[str, Any]
    ) -> None:
        """Copy attributes and environment from source to destination."""
        src_map = {n.get("id"): n for n in src_sg.get("nodes", [])}
        for node in dst_sg.get("nodes", []):
            nid = node.get("id", "")
            if nid in src_map:
                src_node = src_map[nid]
                if not node.get("attributes") and src_node.get("attributes"):
                    node["attributes"] = src_node["attributes"]
                if not node.get("class") and src_node.get("class"):
                    node["class"] = src_node["class"]
        if not dst_sg.get("environment") and src_sg.get("environment"):
            dst_sg["environment"] = src_sg["environment"]
