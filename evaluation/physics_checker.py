"""
Physics consistency checker.

Validates that a sequence of predicted SceneGraphs obeys fundamental physics
constraints (momentum conservation, energy non-increase, etc.).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

_VELOCITY_ORDER = {"zero": 0, "slow": 1, "medium": 2, "fast": 3}


class PhysicsConsistencyChecker:
    """Check a sequence of SceneGraphs for physics constraint violations."""

    def check_sequence(
        self,
        scene_graphs: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Args:
            scene_graphs: Chronological list of SceneGraphs.
        Returns:
            {
                "total_violations": int,
                "violations": [...],
                "summary": str,
            }
        """
        violations: List[Dict[str, Any]] = []

        for i in range(1, len(scene_graphs)):
            prev_sg = scene_graphs[i - 1]
            curr_sg = scene_graphs[i]

            violations.extend(self._check_energy_non_increase(prev_sg, curr_sg, step=i))
            violations.extend(self._check_sudden_appearance(prev_sg, curr_sg, step=i))
            violations.extend(self._check_direction_consistency(prev_sg, curr_sg, step=i))

        summary = (
            f"Checked {len(scene_graphs)} frames: {len(violations)} violation(s) found."
        )
        logger.info(summary)

        return {
            "total_violations": len(violations),
            "violations": violations,
            "summary": summary,
        }

    def _check_energy_non_increase(
        self,
        prev: Dict[str, Any],
        curr: Dict[str, Any],
        step: int,
    ) -> List[Dict[str, Any]]:
        """
        In a dissipative system (with friction), total kinetic energy should
        not increase unless an external force is applied.
        """
        violations = []
        prev_total = self._total_velocity_score(prev)
        curr_total = self._total_velocity_score(curr)

        has_slope = curr.get("environment", {}).get("slope") not in (None, "", "none", "flat")
        if curr_total > prev_total + 1 and not has_slope:
            violations.append({
                "step": step,
                "type": "energy_increase",
                "detail": (
                    f"Total velocity score increased from {prev_total} to {curr_total} "
                    "without an external energy source."
                ),
            })
        return violations

    def _check_sudden_appearance(
        self,
        prev: Dict[str, Any],
        curr: Dict[str, Any],
        step: int,
    ) -> List[Dict[str, Any]]:
        """Objects should not appear or vanish between consecutive frames."""
        violations = []
        prev_ids = {n["id"] for n in prev.get("nodes", [])}
        curr_ids = {n["id"] for n in curr.get("nodes", [])}

        disappeared = prev_ids - curr_ids
        appeared = curr_ids - prev_ids

        for oid in disappeared:
            violations.append({
                "step": step,
                "type": "object_disappeared",
                "detail": f"Object '{oid}' disappeared between frames.",
            })
        for oid in appeared:
            violations.append({
                "step": step,
                "type": "object_appeared",
                "detail": f"Object '{oid}' appeared unexpectedly.",
            })
        return violations

    def _check_direction_consistency(
        self,
        prev: Dict[str, Any],
        curr: Dict[str, Any],
        step: int,
    ) -> List[Dict[str, Any]]:
        """
        A free-moving object (no collision, no boundary) should not
        spontaneously reverse direction.
        """
        violations = []
        curr_colliding = set()
        for edge in curr.get("edges", []):
            if edge.get("relation") in ("colliding", "approaching"):
                curr_colliding.add(edge["from"])
                curr_colliding.add(edge["to"])

        prev_map = {n["id"]: n for n in prev.get("nodes", [])}
        curr_map = {n["id"]: n for n in curr.get("nodes", [])}

        for nid in set(prev_map) & set(curr_map):
            if nid in curr_colliding:
                continue
            prev_dir = prev_map[nid].get("velocity_direction", "").lower()
            curr_dir = curr_map[nid].get("velocity_direction", "").lower()
            if prev_dir == "stationary" or curr_dir == "stationary":
                continue
            if prev_dir and curr_dir and self._is_opposite(prev_dir, curr_dir):
                violations.append({
                    "step": step,
                    "type": "spontaneous_reversal",
                    "detail": (
                        f"Object '{nid}' reversed from '{prev_dir}' to '{curr_dir}' "
                        "without collision or boundary."
                    ),
                })
        return violations

    @staticmethod
    def _total_velocity_score(sg: Dict[str, Any]) -> int:
        return sum(
            _VELOCITY_ORDER.get(n.get("velocity_magnitude", "zero").lower(), 0)
            for n in sg.get("nodes", [])
        )

    @staticmethod
    def _is_opposite(d1: str, d2: str) -> bool:
        opposites = {
            ("left", "right"), ("right", "left"),
            ("up", "down"), ("down", "up"),
            ("leftward", "rightward"), ("rightward", "leftward"),
            ("upward", "downward"), ("downward", "upward"),
        }
        return (d1, d2) in opposites
