"""
Physics constraint checker — code-level collision detection and boundary enforcement.

Runs BETWEEN LLM calls in the autoregressive loop to:
  1. Detect ball-ball collisions from predicted coordinates.
  2. Enforce arena boundaries (reflect + clamp).
  3. Apply friction deceleration.
  4. Generate a collision event description for the next LLM prompt.

All coordinates are normalised [0, 1].
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

BOUNDARY_MIN = 0.05
BOUNDARY_MAX = 0.95
DEFAULT_BALL_RADIUS_NORM = 0.06
DEFAULT_FRICTION = 0.98
SPEED_EPSILON = 0.003


def _get_pos(node: Dict[str, Any]) -> Tuple[float, float]:
    pn = node.get("position_norm", {})
    x = _float(pn.get("x"), 0.5)
    y = _float(pn.get("y"), 0.5)
    return x, y


def _get_vel(node: Dict[str, Any]) -> Tuple[float, float]:
    speed = _float(node.get("speed_norm"), 0.0)
    d = node.get("velocity_direction", "stationary")
    if d == "stationary" or speed < SPEED_EPSILON:
        return 0.0, 0.0
    vx, vy = _direction_to_unit(d)
    return vx * speed, vy * speed


def _direction_to_unit(d: str) -> Tuple[float, float]:
    d = d.lower().strip()
    dx, dy = 0.0, 0.0
    if "right" in d:
        dx = 1.0
    elif "left" in d:
        dx = -1.0
    if "down" in d:
        dy = 1.0
    elif "up" in d:
        dy = -1.0
    mag = math.sqrt(dx * dx + dy * dy)
    if mag > 0:
        dx /= mag
        dy /= mag
    return dx, dy


def _unit_to_direction(vx: float, vy: float) -> str:
    if abs(vx) < 0.001 and abs(vy) < 0.001:
        return "stationary"
    parts: list[str] = []
    if abs(vx) > 0.001:
        parts.append("rightward" if vx > 0 else "leftward")
    if abs(vy) > 0.001:
        parts.append("downward" if vy > 0 else "upward")
    return " and ".join(parts) if parts else "stationary"


def _speed_bucket(s: float) -> str:
    if s < SPEED_EPSILON:
        return "zero"
    if s < 0.015:
        return "slow"
    if s < 0.04:
        return "medium"
    return "fast"


def _float(v, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        return float(v)
    except (ValueError, TypeError):
        return default


def _mass_rank(node: Dict[str, Any]) -> float:
    attrs = node.get("attributes", {})
    rank = _float(attrs.get("mass_rank"), 2.0)
    return max(rank, 0.1)


# ─── Public API ──────────────────────────────────────────────────────────────


def detect_collisions(
    scene_graph: Dict[str, Any],
    ball_radius: float = DEFAULT_BALL_RADIUS_NORM,
) -> List[Dict[str, Any]]:
    """Detect ball-ball collisions based on Euclidean distance."""
    nodes = scene_graph.get("nodes", [])
    collisions: List[Dict[str, Any]] = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            xi, yi = _get_pos(nodes[i])
            xj, yj = _get_pos(nodes[j])
            dist = math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2)
            if dist < ball_radius * 2:
                collisions.append({
                    "object_a": nodes[i].get("id", f"obj_{i}"),
                    "object_b": nodes[j].get("id", f"obj_{j}"),
                    "distance": round(dist, 4),
                    "threshold": round(ball_radius * 2, 4),
                    "pos_a": {"x": round(xi, 4), "y": round(yi, 4)},
                    "pos_b": {"x": round(xj, 4), "y": round(yj, 4)},
                })
    return collisions


def apply_boundary_constraints(
    scene_graph: Dict[str, Any],
    bmin: float = BOUNDARY_MIN,
    bmax: float = BOUNDARY_MAX,
) -> List[str]:
    """Clamp positions and reverse velocity on boundary hits. Returns event descriptions."""
    events: List[str] = []
    for node in scene_graph.get("nodes", []):
        x, y = _get_pos(node)
        vx, vy = _get_vel(node)
        hit = False
        if x <= bmin:
            x = bmin + 0.01
            vx = abs(vx)
            hit = True
        elif x >= bmax:
            x = bmax - 0.01
            vx = -abs(vx)
            hit = True
        if y <= bmin:
            y = bmin + 0.01
            vy = abs(vy)
            hit = True
        elif y >= bmax:
            y = bmax - 0.01
            vy = -abs(vy)
            hit = True

        if hit:
            nid = node.get("id", "obj")
            events.append(f"{nid} hit boundary wall — velocity reversed")
            speed = math.sqrt(vx * vx + vy * vy)
            node["position_norm"] = {"x": round(x, 4), "y": round(y, 4)}
            node["velocity_direction"] = _unit_to_direction(vx, vy)
            node["speed_norm"] = round(speed, 4)
            node["velocity_magnitude"] = _speed_bucket(speed)
            logger.debug("  Boundary: %s clamped to (%.3f, %.3f)", nid, x, y)
    return events


def apply_elastic_collision(
    scene_graph: Dict[str, Any],
    collision: Dict[str, Any],
) -> str:
    """Apply 2D elastic collision between two balls based on mass ranks."""
    nmap = {n.get("id"): n for n in scene_graph.get("nodes", [])}
    na = nmap.get(collision["object_a"])
    nb = nmap.get(collision["object_b"])
    if na is None or nb is None:
        return ""

    xa, ya = _get_pos(na)
    xb, yb = _get_pos(nb)
    vax, vay = _get_vel(na)
    vbx, vby = _get_vel(nb)
    ma = _mass_rank(na)
    mb = _mass_rank(nb)

    dx = xb - xa
    dy = yb - ya
    dist = math.sqrt(dx * dx + dy * dy)
    if dist < 1e-6:
        dx, dy, dist = 1.0, 0.0, 1.0
    nx, ny = dx / dist, dy / dist

    # relative velocity along collision normal
    dvn = (vax - vbx) * nx + (vay - vby) * ny
    if dvn <= 0:
        return ""

    j = (2 * dvn) / (1 / ma + 1 / mb)

    vax_new = vax - (j / ma) * nx
    vay_new = vay - (j / ma) * ny
    vbx_new = vbx + (j / mb) * nx
    vby_new = vby + (j / mb) * ny

    # separate overlapping balls
    overlap = DEFAULT_BALL_RADIUS_NORM * 2 - dist
    if overlap > 0:
        push = overlap / 2 + 0.005
        xa -= nx * push
        ya -= ny * push
        xb += nx * push
        yb += ny * push

    def _update(node, px, py, nvx, nvy):
        speed = math.sqrt(nvx * nvx + nvy * nvy)
        node["position_norm"] = {"x": round(px, 4), "y": round(py, 4)}
        node["velocity_direction"] = _unit_to_direction(nvx, nvy)
        node["speed_norm"] = round(speed, 4)
        node["velocity_magnitude"] = _speed_bucket(speed)
        node["state"] = "moving" if speed >= SPEED_EPSILON else "stationary"

    _update(na, xa, ya, vax_new, vay_new)
    _update(nb, xb, yb, vbx_new, vby_new)

    desc = (
        f"Collision between {collision['object_a']} and {collision['object_b']}: "
        f"exchanged momentum (mass ratio {ma:.0f}:{mb:.0f})"
    )
    logger.info("  Physics: %s", desc)
    return desc


def apply_friction(
    scene_graph: Dict[str, Any],
    factor: float = DEFAULT_FRICTION,
) -> None:
    """Reduce speed_norm by friction factor each frame."""
    for node in scene_graph.get("nodes", []):
        speed = _float(node.get("speed_norm"), 0.0)
        if speed < SPEED_EPSILON:
            continue
        new_speed = speed * factor
        if new_speed < SPEED_EPSILON:
            new_speed = 0.0
            node["velocity_direction"] = "stationary"
            node["state"] = "stationary"
        node["speed_norm"] = round(new_speed, 4)
        node["velocity_magnitude"] = _speed_bucket(new_speed)


def enforce_all(
    scene_graph: Dict[str, Any],
    ball_radius: float = DEFAULT_BALL_RADIUS_NORM,
    friction: float = DEFAULT_FRICTION,
) -> Dict[str, Any]:
    """Run full physics post-processing. Returns collision event info for prompt injection."""
    collisions = detect_collisions(scene_graph, ball_radius)
    collision_descs: list[str] = []
    for c in collisions:
        desc = apply_elastic_collision(scene_graph, c)
        if desc:
            collision_descs.append(desc)

    boundary_events = apply_boundary_constraints(scene_graph)
    apply_friction(scene_graph, friction)

    return {
        "collisions": collisions,
        "collision_descriptions": collision_descs,
        "boundary_events": boundary_events,
    }


def format_events_for_prompt(
    events: Dict[str, Any],
    scene_graph: Dict[str, Any],
) -> str:
    """Format physics events into a text block for the LLM prompt."""
    lines: list[str] = []

    for desc in events.get("collision_descriptions", []):
        lines.append(f"- COLLISION: {desc}")
    for be in events.get("boundary_events", []):
        lines.append(f"- BOUNDARY: {be}")

    nodes = scene_graph.get("nodes", [])
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            xi, yi = _get_pos(nodes[i])
            xj, yj = _get_pos(nodes[j])
            dist = math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2)
            threshold = DEFAULT_BALL_RADIUS_NORM * 2
            if dist < threshold * 2.5 and dist >= threshold:
                lines.append(
                    f"- APPROACHING: {nodes[i].get('id')} and {nodes[j].get('id')} "
                    f"are close (dist={dist:.3f}, collision at <{threshold:.3f})"
                )

    if not lines:
        return "No collisions or boundary events detected."
    return "\n".join(lines)
