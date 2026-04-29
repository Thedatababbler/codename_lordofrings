"""
Module M4 — Immediate Rule Detection (current-frame triggered events).

Based on the current SceneGraph, detect imminent physical events and
pre-select the relevant subset of rules from the RuleDB.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Set

logger = logging.getLogger(__name__)


class ImmediateRuleDetector:
    """
    M4: Detect imminent physical events from a SceneGraph
    and activate the corresponding physics rules.

    Input:  SceneGraph (current frame) + RuleDB
    Output: Detected events + activated rule IDs
    """

    EVENT_DEFINITIONS: Dict[str, Dict[str, Any]] = {
        "imminent_collision": {
            "condition": lambda sg: any(
                e.get("relation") == "approaching" and e.get("distance") == "near"
                for e in sg.get("edges", [])
            ),
            "triggered_rules": ["U001", "U002", "U003", "U007"],
            "description": (
                "Two objects are about to collide. "
                "Momentum conservation and inertia rules are immediately applicable."
            ),
        },
        "active_collision": {
            "condition": lambda sg: any(
                e.get("relation") == "colliding"
                for e in sg.get("edges", [])
            ),
            "triggered_rules": ["U001", "U002", "U003", "U007", "U009"],
            "description": (
                "A collision is currently in progress. "
                "Apply momentum/energy conservation and check for angular momentum."
            ),
        },
        "near_boundary": {
            "condition": lambda sg: bool(sg.get("environment", {}).get("boundaries")),
            "triggered_rules": ["U004"],
            "description": (
                "An object is near a rigid boundary. Reflection rules apply."
            ),
        },
        "object_on_slope": {
            "condition": lambda sg: (
                sg.get("environment", {}).get("slope") not in (None, "", "none", "flat")
            ),
            "triggered_rules": ["U005", "U006"],
            "description": (
                "The surface has a slope. "
                "Gravitational component and friction rules apply."
            ),
        },
        "object_in_motion": {
            "condition": lambda sg: any(
                n.get("state") in ("moving", "rolling", "sliding")
                for n in sg.get("nodes", [])
            ),
            "triggered_rules": ["U006"],
            "description": (
                "At least one object is in motion on a surface. "
                "Friction deceleration applies."
            ),
        },
        "unsupported_object": {
            "condition": lambda sg: any(
                n.get("state") == "falling" or (
                    n.get("velocity_direction", "").lower() in ("downward", "down")
                    and n.get("state") not in ("stationary", "resting")
                )
                for n in sg.get("nodes", [])
            ),
            "triggered_rules": ["U008"],
            "description": "An unsupported object is falling under gravity.",
        },
        "stacked_objects": {
            "condition": lambda sg: any(
                e.get("relation") == "resting_on"
                for e in sg.get("edges", [])
            ),
            "triggered_rules": ["U010"],
            "description": "Objects are stacked; stability rules apply.",
        },
    }

    def detect(
        self,
        scene_graph: Dict[str, Any],
        rule_db: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Returns:
            {
                "detected_events": [{"event": str, "description": str}, ...],
                "activated_rule_ids": [str, ...],
                "activated_rules": [full rule dicts from rule_db],
                "immediate_context": str  (natural-language summary)
            }
        """
        detected_events: List[Dict[str, str]] = []
        activated_ids: Set[str] = set()

        for event_name, event_def in self.EVENT_DEFINITIONS.items():
            try:
                if event_def["condition"](scene_graph):
                    detected_events.append({
                        "event": event_name,
                        "description": event_def["description"],
                    })
                    activated_ids.update(event_def["triggered_rules"])
            except Exception:
                logger.debug("Event check '%s' raised; skipping.", event_name, exc_info=True)

        # Also activate scene-specific rules with high confidence
        for rule in rule_db.get("scene_specific_rules", []):
            if rule.get("confidence", 0) >= 0.7:
                activated_ids.add(rule["rule_id"])

        activated_rules = self._resolve_rules(activated_ids, rule_db)

        context = self._build_context(detected_events)
        logger.info(
            "M4: Detected %d events, activated %d rules.",
            len(detected_events), len(activated_rules),
        )

        return {
            "detected_events": detected_events,
            "activated_rule_ids": sorted(activated_ids),
            "activated_rules": activated_rules,
            "immediate_context": context,
        }

    @staticmethod
    def _resolve_rules(
        rule_ids: Set[str],
        rule_db: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Fetch full rule definitions for the given IDs."""
        all_rules = rule_db.get("universal_rules", []) + rule_db.get("scene_specific_rules", [])
        rule_map = {r["rule_id"]: r for r in all_rules}
        return [rule_map[rid] for rid in sorted(rule_ids) if rid in rule_map]

    @staticmethod
    def _build_context(events: List[Dict[str, str]]) -> str:
        if not events:
            return "No immediate physical events detected; objects continue their current trajectories."
        parts = [f"- {e['event']}: {e['description']}" for e in events]
        return "Detected physical events:\n" + "\n".join(parts)
