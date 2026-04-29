#!/usr/bin/env python3
"""
Sokoban data preprocessor — parse Boxoban levels, solve with BFS, render RGB
frames, and save in the unified VideoSample format.

Symbols:  # wall   (space) floor   $ box   . target   @ player
          * box-on-target   + player-on-target

Usage:
    python scripts/preprocess_sokoban.py \
        --boxoban_root data/raw/boxoban/boxoban-levels/medium \
        --output_dir data/processed/sokoban \
        --split train --max_levels 500 --max_steps 120

Output per level:
    data/processed/sokoban/<split>/<level_id>/
        frames/0000.png ... NNNN.png   (RGB 160×160)
        sample.json                    (metadata + per-frame scene graphs)
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

WALL, FLOOR, BOX, TARGET, PLAYER = 0, 1, 2, 3, 4
BOX_ON_TARGET, PLAYER_ON_TARGET = 5, 6

CHAR_MAP = {
    "#": WALL,
    " ": FLOOR,
    "$": BOX,
    ".": TARGET,
    "@": PLAYER,
    "*": BOX_ON_TARGET,
    "+": PLAYER_ON_TARGET,
}

CELL_SIZE = 16
COLORS = {
    WALL:             (80,  80,  80),
    FLOOR:            (220, 220, 200),
    TARGET:           (220, 180, 180),
    BOX:              (180, 120,  50),
    BOX_ON_TARGET:    (50,  180,  50),
    PLAYER:           (50,   80, 200),
    PLAYER_ON_TARGET: (100, 100, 220),
}

ACTIONS = {
    0: (0, 0, "noop"),
    1: (-1, 0, "up"),
    2: (1, 0, "down"),
    3: (0, -1, "left"),
    4: (0, 1, "right"),
}


# ─── Level parsing ───────────────────────────────────────────────────────────

def parse_boxoban_file(path: str) -> List[np.ndarray]:
    """Parse a Boxoban text file into a list of 2D grids."""
    levels: List[np.ndarray] = []
    current_rows: List[List[int]] = []

    with open(path, "r") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(";"):
                if current_rows:
                    levels.append(np.array(current_rows, dtype=np.int8))
                    current_rows = []
                continue
            if not line:
                continue
            row = [CHAR_MAP.get(c, FLOOR) for c in line]
            while len(row) < 10:
                row.append(WALL)
            current_rows.append(row[:10])

    if current_rows:
        levels.append(np.array(current_rows, dtype=np.int8))
    return levels


# ─── Rendering ───────────────────────────────────────────────────────────────

def render_grid(grid: np.ndarray, cell_size: int = CELL_SIZE) -> Image.Image:
    h, w = grid.shape
    img = Image.new("RGB", (w * cell_size, h * cell_size))
    draw = ImageDraw.Draw(img)

    for r in range(h):
        for c in range(w):
            val = int(grid[r, c])
            color = COLORS.get(val, COLORS[FLOOR])
            x0, y0 = c * cell_size, r * cell_size
            x1, y1 = x0 + cell_size - 1, y0 + cell_size - 1

            if val == WALL:
                draw.rectangle([x0, y0, x1, y1], fill=color)
            elif val in (PLAYER, PLAYER_ON_TARGET):
                bg = COLORS[TARGET] if val == PLAYER_ON_TARGET else COLORS[FLOOR]
                draw.rectangle([x0, y0, x1, y1], fill=bg)
                margin = cell_size // 5
                draw.ellipse([x0+margin, y0+margin, x1-margin, y1-margin], fill=color)
            elif val in (BOX, BOX_ON_TARGET):
                bg = COLORS[TARGET] if val == BOX_ON_TARGET else COLORS[FLOOR]
                draw.rectangle([x0, y0, x1, y1], fill=bg)
                margin = cell_size // 6
                draw.rectangle([x0+margin, y0+margin, x1-margin, y1-margin], fill=color)
            elif val == TARGET:
                draw.rectangle([x0, y0, x1, y1], fill=COLORS[FLOOR])
                cx, cy = x0 + cell_size // 2, y0 + cell_size // 2
                r_dot = cell_size // 5
                draw.ellipse([cx-r_dot, cy-r_dot, cx+r_dot, cy+r_dot], fill=color)
            else:
                draw.rectangle([x0, y0, x1, y1], fill=color)
    return img


# ─── Game logic ──────────────────────────────────────────────────────────────

def find_player(grid: np.ndarray) -> Tuple[int, int]:
    for val in (PLAYER, PLAYER_ON_TARGET):
        positions = np.argwhere(grid == val)
        if len(positions) > 0:
            return int(positions[0][0]), int(positions[0][1])
    raise ValueError("No player found in grid")


def step(grid: np.ndarray, action: int) -> Tuple[np.ndarray, bool, str]:
    """Apply action, return (new_grid, done, event_desc)."""
    dr, dc, name = ACTIONS[action]
    if dr == 0 and dc == 0:
        return grid.copy(), is_solved(grid), "noop"

    new_grid = grid.copy()
    pr, pc = find_player(new_grid)
    nr, nc = pr + dr, pc + dc

    if not (0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1]):
        return new_grid, is_solved(new_grid), "blocked_boundary"
    if new_grid[nr, nc] == WALL:
        return new_grid, is_solved(new_grid), "blocked_wall"

    event = "move"

    if new_grid[nr, nc] in (BOX, BOX_ON_TARGET):
        br, bc = nr + dr, nc + dc
        if not (0 <= br < grid.shape[0] and 0 <= bc < grid.shape[1]):
            return new_grid, is_solved(new_grid), "push_blocked"
        if new_grid[br, bc] in (WALL, BOX, BOX_ON_TARGET):
            return new_grid, is_solved(new_grid), "push_blocked"

        target_behind = new_grid[br, bc] == TARGET
        new_grid[br, bc] = BOX_ON_TARGET if target_behind else BOX

        was_on_target = new_grid[nr, nc] == BOX_ON_TARGET
        new_grid[nr, nc] = PLAYER_ON_TARGET if was_on_target else PLAYER

        was_player_on_target = grid[pr, pc] == PLAYER_ON_TARGET
        new_grid[pr, pc] = TARGET if was_player_on_target else FLOOR
        event = "push"
    else:
        target_dest = new_grid[nr, nc] == TARGET
        new_grid[nr, nc] = PLAYER_ON_TARGET if target_dest else PLAYER

        was_on_target = grid[pr, pc] == PLAYER_ON_TARGET
        new_grid[pr, pc] = TARGET if was_on_target else FLOOR

    return new_grid, is_solved(new_grid), event


def is_solved(grid: np.ndarray) -> bool:
    return int(np.sum(grid == BOX)) == 0 and int(np.sum(grid == PLAYER)) >= 0 and \
           int(np.sum((grid == TARGET) | (grid == PLAYER_ON_TARGET))) == 0 or \
           (int(np.sum(grid == BOX)) == 0 and int(np.sum(grid == TARGET)) == 0)


def is_solved_v2(grid: np.ndarray) -> bool:
    """Solved when no standalone box remains (all boxes are on targets)."""
    return int(np.sum(grid == BOX)) == 0


# ─── BFS Solver ──────────────────────────────────────────────────────────────

def _grid_key(grid: np.ndarray) -> bytes:
    return grid.tobytes()


def solve_bfs(grid: np.ndarray, max_nodes: int = 50_000) -> Optional[List[int]]:
    """BFS solver. Returns list of actions or None if unsolvable within budget."""
    import time
    deadline = time.monotonic() + 10.0
    start_key = _grid_key(grid)
    queue = collections.deque([(grid.copy(), [])])
    visited = {start_key}

    while queue:
        if len(visited) > max_nodes or time.monotonic() > deadline:
            return None
        current, actions = queue.popleft()

        for a in [1, 2, 3, 4]:
            new_grid, done, _ = step(current, a)
            key = _grid_key(new_grid)
            if key in visited:
                continue
            visited.add(key)
            new_actions = actions + [a]
            if is_solved_v2(new_grid):
                return new_actions
            queue.append((new_grid, new_actions))

    return None


# ─── Scene graph extraction ─────────────────────────────────────────────────

def _get_box_positions(grid: np.ndarray) -> List[Tuple[int, int]]:
    """Return all box positions in scan order."""
    positions = []
    h, w = grid.shape
    for r in range(h):
        for c in range(w):
            if int(grid[r, c]) in (BOX, BOX_ON_TARGET):
                positions.append((r, c))
    return positions


def _match_boxes(
    prev_positions: List[Tuple[int, int]],
    curr_positions: List[Tuple[int, int]],
    prev_ids: List[str],
) -> List[str]:
    """Match current box positions to previous frame's box IDs by proximity.

    Since only 1 box can move per step and only by 1 cell, we greedily match
    identical positions first, then assign the remaining one.
    """
    n = len(curr_positions)
    if n != len(prev_positions) or n != len(prev_ids):
        return [f"box_{i}" for i in range(n)]

    prev_map = {pos: bid for pos, bid in zip(prev_positions, prev_ids)}
    used_ids: set = set()
    result: List[Optional[str]] = [None] * n

    for i, pos in enumerate(curr_positions):
        if pos in prev_map and prev_map[pos] not in used_ids:
            result[i] = prev_map[pos]
            used_ids.add(prev_map[pos])

    remaining_ids = [bid for bid in prev_ids if bid not in used_ids]
    j = 0
    for i in range(n):
        if result[i] is None:
            result[i] = remaining_ids[j] if j < len(remaining_ids) else f"box_{i}"
            j += 1

    return result  # type: ignore[return-value]


def grid_to_scene_graph(
    grid: np.ndarray,
    frame_idx: int,
    action: int = 0,
    event: str = "",
    box_ids: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], List[str], List[Tuple[int, int]]]:
    """Convert grid to scene graph. Returns (sg, box_ids, box_positions)."""
    h, w = grid.shape
    nodes: List[Dict[str, Any]] = []

    pr, pc = find_player(grid)
    nodes.append({
        "id": "player",
        "class": "player",
        "position_grid": {"row": int(pr), "col": int(pc)},
        "position_norm": {"x": round((pc + 0.5) / w, 4), "y": round((pr + 0.5) / h, 4)},
        "state": "active",
    })

    curr_box_positions = _get_box_positions(grid)
    if box_ids is None:
        curr_box_ids = [f"box_{i}" for i in range(len(curr_box_positions))]
    else:
        curr_box_ids = box_ids

    for (r, c), bid in zip(curr_box_positions, curr_box_ids):
        on_target = int(grid[r, c]) == BOX_ON_TARGET
        nodes.append({
            "id": bid,
            "class": "box",
            "position_grid": {"row": r, "col": c},
            "position_norm": {"x": round((c + 0.5) / w, 4), "y": round((r + 0.5) / h, 4)},
            "state": "on_target" if on_target else "free",
        })

    targets: List[Dict[str, Any]] = []
    for r in range(h):
        for c in range(w):
            v = int(grid[r, c])
            if v in (TARGET, PLAYER_ON_TARGET):
                targets.append({"row": r, "col": c})

    walls: List[Dict[str, Any]] = []
    for r in range(h):
        for c in range(w):
            if int(grid[r, c]) == WALL:
                walls.append({"row": r, "col": c})

    sg = {
        "frame_id": frame_idx,
        "action_taken": ACTIONS[action][2],
        "event": event,
        "nodes": nodes,
        "environment": {
            "grid_size": {"rows": h, "cols": w},
            "targets": targets,
            "walls": walls,
            "num_walls": len(walls),
        },
    }
    return sg, curr_box_ids, curr_box_positions


# ─── Main processing ────────────────────────────────────────────────────────

def process_level(
    grid: np.ndarray,
    level_id: str,
    output_dir: Path,
    max_steps: int = 120,
) -> Optional[Dict[str, Any]]:
    """Solve a level and save frames + metadata."""
    actions = solve_bfs(grid, max_nodes=50_000)
    if actions is None:
        return None
    if len(actions) > max_steps:
        actions = actions[:max_steps]

    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    scene_graphs: List[Dict[str, Any]] = []
    current = grid.copy()

    img = render_grid(current)
    img.save(frames_dir / "0000.png")
    sg0, prev_box_ids, prev_box_pos = grid_to_scene_graph(current, 0, action=0, event="start")
    scene_graphs.append(sg0)

    for i, action in enumerate(actions):
        current, done, event = step(current, action)
        img = render_grid(current)
        img.save(frames_dir / f"{i+1:04d}.png")

        curr_box_pos = _get_box_positions(current)
        matched_ids = _match_boxes(prev_box_pos, curr_box_pos, prev_box_ids)

        sg, prev_box_ids, prev_box_pos = grid_to_scene_graph(
            current, i + 1, action=action, event=event, box_ids=matched_ids,
        )
        scene_graphs.append(sg)
        if done:
            break

    num_frames = len(scene_graphs)
    conditioning = max(1, num_frames // 3)

    sample_meta = {
        "video_id": level_id,
        "dataset": "sokoban",
        "grid_size": [int(grid.shape[0]), int(grid.shape[1])],
        "num_boxes": int(np.sum((grid == BOX) | (grid == BOX_ON_TARGET))),
        "solution_length": len(actions),
        "num_frames": num_frames,
        "conditioning_frames": conditioning,
        "solved": bool(is_solved_v2(current)),
        "actions": [ACTIONS[a][2] for a in actions[:num_frames-1]],
    }

    sample_data = {
        "meta": sample_meta,
        "scene_graphs": scene_graphs,
        "attribute_gt": {
            "objects": [
                {"object_id": "player", "color": "blue", "class": "player"},
            ] + [
                {"object_id": f"box_{i}", "color": "brown", "class": "box"}
                for i in range(sample_meta["num_boxes"])
            ],
        },
    }

    with open(output_dir / "sample.json", "w") as f:
        json.dump(sample_data, f, indent=2)

    return sample_meta


def main():
    parser = argparse.ArgumentParser(description="Preprocess Boxoban → VideoSample format")
    parser.add_argument("--boxoban_root", type=str,
                        default="data/raw/boxoban/boxoban-levels/medium")
    parser.add_argument("--output_dir", type=str,
                        default="data/processed/sokoban")
    parser.add_argument("--split", type=str, default="train",
                        choices=["train", "valid", "test"])
    parser.add_argument("--max_levels", type=int, default=500)
    parser.add_argument("--max_steps", type=int, default=120)
    args = parser.parse_args()

    boxoban_dir = Path(args.boxoban_root) / args.split
    if not boxoban_dir.exists():
        logger.error("Boxoban dir not found: %s", boxoban_dir)
        sys.exit(1)

    output_root = Path(args.output_dir) / args.split
    output_root.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(boxoban_dir.glob("*.txt"))
    logger.info("Found %d Boxoban files in %s", len(txt_files), boxoban_dir)

    all_levels: List[Tuple[str, np.ndarray]] = []
    for tf in txt_files:
        levels = parse_boxoban_file(str(tf))
        stem = tf.stem
        for i, grid in enumerate(levels):
            lid = f"sokoban_{stem}_{i:04d}"
            all_levels.append((lid, grid))
            if len(all_levels) >= args.max_levels:
                break
        if len(all_levels) >= args.max_levels:
            break

    logger.info("Loaded %d levels, processing...", len(all_levels))

    index = []
    solved_count = 0
    skipped = 0
    for idx, (lid, grid) in enumerate(all_levels):
        out_dir = output_root / lid
        result = process_level(grid, lid, out_dir, args.max_steps)
        if result is None:
            skipped += 1
            if (idx + 1) % 20 == 0:
                logger.info("  [%d/%d] %s: BFS failed, skipped=%d", idx + 1, len(all_levels), lid, skipped)
            continue
        result["sample_dir"] = str(out_dir.resolve())
        index.append(result)
        if result["solved"]:
            solved_count += 1
        if (idx + 1) % 20 == 0:
            logger.info("  [%d/%d] processed=%d solved=%d skipped=%d", idx + 1, len(all_levels), len(index), solved_count, skipped)

    index_path = Path(args.output_dir) / f"index_{args.split}.json"
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)

    logger.info(
        "Done! %d/%d levels processed, %d solved. Index: %s",
        len(index), len(all_levels), solved_count, index_path,
    )
    if index:
        lengths = [e["solution_length"] for e in index]
        logger.info(
            "Solution length: mean=%.1f, median=%.1f, max=%d",
            np.mean(lengths), np.median(lengths), max(lengths),
        )


if __name__ == "__main__":
    main()
