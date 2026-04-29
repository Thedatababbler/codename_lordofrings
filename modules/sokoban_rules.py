"""
Sokoban rule checker — validates predicted scene graph transitions against
the deterministic game rules.

Two levels of checks:
  Level 1 (Hard physics): impossible state transitions
  Level 2 (Strategy):     deadlock detection (legal but guaranteed failure)

Usage:
    checker = SokobanRuleChecker(grid_rows=10, grid_cols=10, wall_positions=[...], target_positions=[...])
    report = checker.check_transition(prev_sg, next_sg, action)
    report.violations     # list of rule violation dicts
    report.deadlocks      # list of deadlock dicts
    report.is_valid       # True if no hard violations
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


@dataclass
class TransitionReport:
    """Result of checking one scene graph transition."""
    action: str
    violations: List[Dict[str, Any]] = field(default_factory=list)
    deadlocks: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.violations) == 0

    @property
    def num_violations(self) -> int:
        return len(self.violations)

    @property
    def num_deadlocks(self) -> int:
        return len(self.deadlocks)


@dataclass
class TrajectoryReport:
    """Aggregated report for a full trajectory."""
    steps: List[TransitionReport] = field(default_factory=list)

    @property
    def total_violations(self) -> int:
        return sum(s.num_violations for s in self.steps)

    @property
    def total_deadlocks(self) -> int:
        return sum(s.num_deadlocks for s in self.steps)

    @property
    def violation_rate(self) -> float:
        if not self.steps:
            return 0.0
        return sum(1 for s in self.steps if not s.is_valid) / len(self.steps)

    @property
    def deadlock_rate(self) -> float:
        if not self.steps:
            return 0.0
        return sum(1 for s in self.steps if s.num_deadlocks > 0) / len(self.steps)

    @property
    def valid_step_rate(self) -> float:
        if not self.steps:
            return 0.0
        return sum(1 for s in self.steps if s.is_valid and s.num_deadlocks == 0) / len(self.steps)

    def summary(self) -> Dict[str, Any]:
        viol_types: Dict[str, int] = {}
        for s in self.steps:
            for v in s.violations:
                t = v.get("rule", "unknown")
                viol_types[t] = viol_types.get(t, 0) + 1
        return {
            "num_steps": len(self.steps),
            "total_violations": self.total_violations,
            "total_deadlocks": self.total_deadlocks,
            "violation_rate": round(self.violation_rate, 4),
            "deadlock_rate": round(self.deadlock_rate, 4),
            "valid_step_rate": round(self.valid_step_rate, 4),
            "violation_breakdown": viol_types,
        }


ACTION_DELTAS = {
    "up":    (-1,  0),
    "down":  ( 1,  0),
    "left":  ( 0, -1),
    "right": ( 0,  1),
    "noop":  ( 0,  0),
}


class SokobanRuleChecker:
    """Validates Sokoban scene graph transitions against game rules."""

    def __init__(
        self,
        grid_rows: int = 10,
        grid_cols: int = 10,
        wall_positions: Optional[List[Dict[str, int]]] = None,
        target_positions: Optional[List[Dict[str, int]]] = None,
    ):
        self.rows = grid_rows
        self.cols = grid_cols
        self.walls: Set[Tuple[int, int]] = set()
        self.targets: Set[Tuple[int, int]] = set()

        if wall_positions:
            for w in wall_positions:
                self.walls.add((w["row"], w["col"]))
        if target_positions:
            for t in target_positions:
                self.targets.add((t["row"], t["col"]))

    @classmethod
    def from_scene_graph(cls, sg: Dict[str, Any]) -> "SokobanRuleChecker":
        """Build checker from a scene graph's environment field."""
        env = sg.get("environment", {})
        gs = env.get("grid_size", {})
        rows = gs.get("rows", 10) if isinstance(gs, dict) else gs[0]
        cols = gs.get("cols", 10) if isinstance(gs, dict) else gs[1]
        return cls(
            grid_rows=rows,
            grid_cols=cols,
            wall_positions=env.get("walls", []),
            target_positions=env.get("targets", []),
        )

    @classmethod
    def from_sample_json(cls, sample_data: Dict[str, Any]) -> "SokobanRuleChecker":
        """Build from sample.json loaded data."""
        sgs = sample_data.get("scene_graphs", [])
        if not sgs:
            return cls()
        sg0 = sgs[0]
        env = sg0.get("environment", {})
        gs = env.get("grid_size", {})
        rows = gs.get("rows", 10) if isinstance(gs, dict) else gs[0]
        cols = gs.get("cols", 10) if isinstance(gs, dict) else gs[1]
        return cls(
            grid_rows=rows,
            grid_cols=cols,
            target_positions=env.get("targets", []),
        )

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _get_grid_pos(node: Dict[str, Any]) -> Tuple[int, int]:
        pg = node.get("position_grid", {})
        return (pg.get("row", -1), pg.get("col", -1))

    @staticmethod
    def _norm_to_grid(node: Dict[str, Any], rows: int, cols: int) -> Tuple[int, int]:
        pn = node.get("position_norm", {})
        x = pn.get("x", 0.5)
        y = pn.get("y", 0.5)
        c = int(x * cols)
        r = int(y * rows)
        return (min(r, rows - 1), min(c, cols - 1))

    def _get_pos(self, node: Dict[str, Any]) -> Tuple[int, int]:
        pos = self._get_grid_pos(node)
        if pos[0] >= 0 and pos[1] >= 0:
            return pos
        return self._norm_to_grid(node, self.rows, self.cols)

    @staticmethod
    def _extract_objects(sg: Dict[str, Any]) -> Tuple[Optional[Dict], List[Dict]]:
        player = None
        boxes = []
        for node in sg.get("nodes", []):
            if node.get("class") == "player" or node.get("id") == "player":
                player = node
            elif node.get("class") == "box" or (node.get("id", "").startswith("box")):
                boxes.append(node)
        return player, boxes

    def _is_wall(self, r: int, c: int) -> bool:
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return True
        return (r, c) in self.walls

    def _is_target(self, r: int, c: int) -> bool:
        return (r, c) in self.targets

    # ── Level 1: Hard rule checks ────────────────────────────────────────

    def check_transition(
        self,
        prev_sg: Dict[str, Any],
        next_sg: Dict[str, Any],
        action: str,
    ) -> TransitionReport:
        report = TransitionReport(action=action)

        prev_player, prev_boxes = self._extract_objects(prev_sg)
        next_player, next_boxes = self._extract_objects(next_sg)

        if not prev_player or not next_player:
            report.violations.append({
                "rule": "R6_player_exists",
                "detail": "Player missing in scene graph",
            })
            return report

        pp = self._get_pos(prev_player)
        np_ = self._get_pos(next_player)
        delta = ACTION_DELTAS.get(action, (0, 0))

        # R1: Wall collision check
        if self._is_wall(np_[0], np_[1]):
            report.violations.append({
                "rule": "R1_wall_penetration",
                "detail": f"Player predicted at wall ({np_[0]},{np_[1]})",
            })

        # R2: Single-step movement
        dr = abs(np_[0] - pp[0])
        dc = abs(np_[1] - pp[1])
        if dr + dc > 1 and action != "noop":
            report.violations.append({
                "rule": "R2_multi_step",
                "detail": f"Player moved {dr+dc} cells in one step: {pp}→{np_}",
            })

        # R2b: Movement matches action direction
        actual_delta = (np_[0] - pp[0], np_[1] - pp[1])
        if action != "noop" and actual_delta != (0, 0) and actual_delta != delta:
            report.violations.append({
                "rule": "R2b_wrong_direction",
                "detail": f"Action '{action}' expects delta {delta}, got {actual_delta}",
            })

        # Build box position maps
        prev_box_map = {}
        for b in prev_boxes:
            pos = self._get_pos(b)
            prev_box_map[b["id"]] = pos

        next_box_map = {}
        for b in next_boxes:
            pos = self._get_pos(b)
            next_box_map[b["id"]] = pos

        # R5: Unpushed boxes must stay
        expected_push_pos = (pp[0] + delta[0], pp[1] + delta[1])
        pushed_box_id = None
        for bid, bpos in prev_box_map.items():
            if bpos == expected_push_pos:
                pushed_box_id = bid
                break

        boxes_moved = 0
        for bid in prev_box_map:
            if bid not in next_box_map:
                report.violations.append({
                    "rule": "R6b_box_disappeared",
                    "detail": f"Box '{bid}' disappeared",
                })
                continue
            old_pos = prev_box_map[bid]
            new_pos = next_box_map[bid]
            if old_pos != new_pos:
                boxes_moved += 1
                if bid != pushed_box_id:
                    report.violations.append({
                        "rule": "R5_spontaneous_move",
                        "detail": f"Box '{bid}' moved {old_pos}→{new_pos} without being pushed",
                    })

        # R4: Only one box can be pushed
        if boxes_moved > 1:
            report.violations.append({
                "rule": "R4_multi_push",
                "detail": f"{boxes_moved} boxes moved in one step",
            })

        # R3: Push direction must match player direction
        if pushed_box_id and pushed_box_id in next_box_map:
            box_old = prev_box_map[pushed_box_id]
            box_new = next_box_map[pushed_box_id]
            box_delta = (box_new[0] - box_old[0], box_new[1] - box_old[1])
            if box_delta != (0, 0) and box_delta != delta:
                report.violations.append({
                    "rule": "R3_wrong_push_dir",
                    "detail": f"Box '{pushed_box_id}' pushed {box_delta}, expected {delta}",
                })

        # R4b: Push blocked check (box behind box or wall)
        if pushed_box_id and pushed_box_id in next_box_map:
            box_old = prev_box_map[pushed_box_id]
            behind = (box_old[0] + delta[0], box_old[1] + delta[1])
            if self._is_wall(behind[0], behind[1]):
                box_new = next_box_map[pushed_box_id]
                if box_old != box_new:
                    report.violations.append({
                        "rule": "R4b_push_into_wall",
                        "detail": f"Box '{pushed_box_id}' pushed into wall at {behind}",
                    })
            other_box_at_behind = any(
                pos == behind for bid2, pos in prev_box_map.items() if bid2 != pushed_box_id
            )
            if other_box_at_behind:
                box_new = next_box_map[pushed_box_id]
                if box_old != box_new:
                    report.violations.append({
                        "rule": "R4c_push_into_box",
                        "detail": f"Box '{pushed_box_id}' pushed into another box at {behind}",
                    })

        # Box on wall check
        for b in next_boxes:
            bpos = self._get_pos(b)
            if self._is_wall(bpos[0], bpos[1]):
                report.violations.append({
                    "rule": "R1b_box_on_wall",
                    "detail": f"Box '{b['id']}' at wall ({bpos[0]},{bpos[1]})",
                })

        # ── Level 2: Deadlock checks ────────────────────────────────────
        self._check_deadlocks(next_boxes, next_box_map, report)

        return report

    def _check_deadlocks(
        self,
        boxes: List[Dict],
        box_map: Dict[str, Tuple[int, int]],
        report: TransitionReport,
    ):
        all_box_positions = set(box_map.values())

        for b in boxes:
            pos = self._get_pos(b)
            if self._is_target(pos[0], pos[1]):
                continue

            r, c = pos
            blocked_up    = self._is_wall(r-1, c) or (r-1, c) in all_box_positions
            blocked_down  = self._is_wall(r+1, c) or (r+1, c) in all_box_positions
            blocked_left  = self._is_wall(r, c-1) or (r, c-1) in all_box_positions
            blocked_right = self._is_wall(r, c+1) or (r, c+1) in all_box_positions

            wall_up    = self._is_wall(r-1, c)
            wall_down  = self._is_wall(r+1, c)
            wall_left  = self._is_wall(r, c-1)
            wall_right = self._is_wall(r, c+1)

            # S1: Corner deadlock
            if (wall_up and wall_left) or (wall_up and wall_right) or \
               (wall_down and wall_left) or (wall_down and wall_right):
                report.deadlocks.append({
                    "rule": "S1_corner_deadlock",
                    "box_id": b["id"],
                    "position": pos,
                    "detail": f"Box '{b['id']}' at ({r},{c}) is in a corner with no target",
                })

            # S2: Wall-line deadlock
            if wall_up or wall_down:
                has_target_on_row = any(
                    tr == r for (tr, tc) in self.targets
                )
                if not has_target_on_row:
                    if wall_up or wall_down:
                        report.deadlocks.append({
                            "rule": "S2_wall_line_deadlock",
                            "box_id": b["id"],
                            "position": pos,
                            "detail": f"Box '{b['id']}' at ({r},{c}) against horizontal wall, no target in this row",
                        })

            if wall_left or wall_right:
                has_target_on_col = any(
                    tc == c for (tr, tc) in self.targets
                )
                if not has_target_on_col:
                    report.deadlocks.append({
                        "rule": "S2_wall_line_deadlock",
                        "box_id": b["id"],
                        "position": pos,
                        "detail": f"Box '{b['id']}' at ({r},{c}) against vertical wall, no target in this column",
                    })

    # ── Trajectory-level evaluation ──────────────────────────────────────

    def check_trajectory(
        self,
        scene_graphs: List[Dict[str, Any]],
        actions: List[str],
    ) -> TrajectoryReport:
        traj_report = TrajectoryReport()
        n = min(len(scene_graphs) - 1, len(actions))
        for i in range(n):
            step_report = self.check_transition(
                scene_graphs[i], scene_graphs[i + 1], actions[i],
            )
            traj_report.steps.append(step_report)
        return traj_report


# ── Rule descriptions for LLM prompts ────────────────────────────────────

SOKOBAN_RULES_TEXT = """## Sokoban Game Rules

### Movement Rules
1. The player can move exactly ONE cell per step: up, down, left, or right.
2. The player CANNOT move into a wall cell or outside the grid boundary.
3. The player CANNOT move into a cell occupied by a box UNLESS the cell directly behind the box (in the push direction) is empty (floor or target).

### Push Rules
4. When the player moves into a box, the box is PUSHED one cell in the same direction.
5. A box can ONLY be pushed, NEVER pulled. The player must be directly behind the box relative to the push direction.
6. A box CANNOT be pushed if the cell behind it contains a wall or another box.
7. Only ONE box can be pushed per move. If two boxes are in a line, neither can be pushed in that direction.

### Conservation Rules
8. Boxes that are NOT pushed must remain in their exact same position.
9. There is always exactly ONE player on the board.
10. The number of boxes never changes.

### Goal
11. The puzzle is solved when ALL boxes are on target positions (marked cells).

### Deadlock Awareness (important for strategy)
12. A box pushed into a corner (two adjacent walls) that is NOT a target position can NEVER be moved again — this makes the puzzle unsolvable.
13. A box pushed against a wall where no target exists along that wall edge is likely permanently stuck.
"""

SOKOBAN_RULES_COMPACT = (
    "Rules: player moves 1 cell/step (up/down/left/right). "
    "Cannot enter walls. Push box by moving into it if cell behind box is empty. "
    "Cannot push 2 boxes. Cannot pull boxes. Unpushed boxes stay. "
    "DEADLOCK: box in non-target corner = unsolvable."
)
