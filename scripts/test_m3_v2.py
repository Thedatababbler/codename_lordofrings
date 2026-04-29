#!/usr/bin/env python3
"""
M3 Multi-Frame VLM Prediction Accuracy Test — v2.

New in v2 vs v1:
  1. Image resolution ablation: 112 (original), 256, 512.
  2. VLM outputs normalised [0,1] coordinates for object position.
  3. Position evaluation uses both qualitative bins AND L2 distance
     against corrected CoPhy 2D GT (_position_2d_norm).
  4. All direction/position comparisons use corrected image-space coords.
  5. Window size fixed at 30 (best from v1) to isolate resolution effect.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)

# ─── Prompt with normalised coordinates ──────────────────────────────────────

PROMPT_NORM = """\
You are given {num_context_frames} consecutive video frames of a physics simulation. The frames are in chronological order; image 1 is the **first (earliest)** frame, image {current_frame_index} is the **last (current)** frame.

Known physical attributes of the objects (from historical observations):
{attribute_db_summary}

## Instructions
1. Identify every object visible in the images.
2. For EACH object, estimate its **normalised position** in TWO frames:
   - **position_norm**: its position in the LAST (current) image {current_frame_index}.
   - **position_norm_first**: its position in the FIRST image (image 1).
   Normalised coordinates: x_norm 0.0 = left edge, 1.0 = right edge; y_norm 0.0 = top edge, 1.0 = bottom edge.
3. The downstream system will AUTOMATICALLY compute velocity direction from the difference of these two positions. You do NOT need to estimate velocity — just provide accurate positions.
4. Describe spatial relationships (edges) between objects in the current frame.
5. Describe the environment.

## Output Format — valid JSON only
{{
  "nodes": [
    {{
      "id": "descriptive_id_with_color (e.g. ball_red, sphere_blue)",
      "class": "object category (e.g., sphere, cube, cylinder)",
      "position": {{"x": "qualitative (left | center | right)", "y": "qualitative (top | middle | bottom)"}},
      "position_norm": {{"x": 0.50, "y": 0.50}},
      "position_norm_first": {{"x": 0.30, "y": 0.40}},
      "state": "moving | stationary | colliding | bouncing | rolling | sliding",
      "attributes": {{... known attributes ...}}
    }}
  ],
  "edges": [
    {{
      "from": "object_A",
      "to": "object_B",
      "relation": "approaching | receding | colliding | resting_on | above | beside | no_interaction",
      "distance": "near | medium | far",
      "estimated_time_to_contact": "imminent | 1-2 frames | 5+ frames | never"
    }}
  ],
  "environment": {{
    "surface": "surface description",
    "friction_level": "low | medium | high",
    "gravity_direction": "downward",
    "slope": "slope description or none",
    "boundaries": ["list of boundaries"]
  }}
}}
"""


# ─── GT Loading ──────────────────────────────────────────────────────────────

def load_sample(sample_dir: Path) -> dict:
    with open(sample_dir / "sample.json", "r") as f:
        data = json.load(f)
    frames_dir = sample_dir / "frames"
    frame_paths = sorted(frames_dir.glob("*.png"))
    frames = [Image.open(p).convert("RGB") for p in frame_paths]
    return {
        "meta": data.get("meta", {}),
        "frames": frames,
        "attribute_gt": data.get("attribute_gt", {}),
        "scene_graphs_ab": data.get("scene_graphs_ab", []),
    }


def gt_at_frame(sg_ab: list, frame_idx: int):
    for sg in sg_ab:
        if sg.get("frame_idx") == frame_idx:
            return sg
    if 0 <= frame_idx < len(sg_ab):
        return sg_ab[frame_idx]
    return None


# ─── CoPhy 3D → Image 2D conversion ─────────────────────────────────────────

ARENA_HALF = 5.0

def pos3d_to_image_norm(pos_3d: list) -> dict:
    """CoPhy 3D → normalised image coords [0,1].

    CoPhy +X = image left, CoPhy +Y = image bottom.
    Negate both, then map [-5,5] → [0,1].
    """
    ix = -pos_3d[0]
    iy = -pos_3d[1]
    nx = (ix + ARENA_HALF) / (2 * ARENA_HALF)
    ny = (ARENA_HALF - iy) / (2 * ARENA_HALF)  # flip so top=0, bottom=1
    return {"x": round(max(0, min(1, nx)), 4), "y": round(max(0, min(1, ny)), 4)}


def pos3d_to_qualitative(pos_3d: list) -> dict:
    ix = -pos_3d[0]
    iy = -pos_3d[1]
    third = ARENA_HALF / 3.0
    qx = "left" if ix < -third else ("right" if ix > third else "center")
    qy = "top" if iy > third else ("bottom" if iy < -third else "middle")
    return {"x": qx, "y": qy}


def vel3d_to_image_dir(vel_3d: list) -> str:
    vx, vy = -vel_3d[0], -vel_3d[1]
    speed = math.sqrt(vx**2 + vy**2)
    if speed < 0.05:
        return "stationary"
    dirs = []
    if abs(vx) > 0.1:
        dirs.append("rightward" if vx > 0 else "leftward")
    if abs(vy) > 0.1:
        dirs.append("upward" if vy > 0 else "downward")
    return " and ".join(dirs) if dirs else "stationary"


def gt_speed_bucket(speed: float) -> str:
    if speed < 0.05:
        return "zero"
    if speed < 0.5:
        return "slow"
    if speed < 2.0:
        return "medium"
    return "fast"


# ─── Colour matching ─────────────────────────────────────────────────────────

_COLOUR_WORDS = {
    "red", "green", "blue", "yellow", "orange", "purple",
    "cyan", "magenta", "white", "black", "brown", "pink", "gray", "grey",
}


def extract_colour(s: str):
    s_lower = s.lower().replace("_", " ").replace("-", " ")
    for c in _COLOUR_WORDS:
        if c in s_lower:
            return c
    return None


def build_colour_mapping(pred_nodes, gt_nodes, gt_attrs):
    gt_colour_map = {}
    for obj in gt_attrs.get("objects", []):
        gt_colour_map[obj["object_id"]] = obj.get("color", "").lower()
    mapping = {}
    used_gt = set()
    for pn in pred_nodes:
        pc = extract_colour(pn.get("id", ""))
        if not pc:
            continue
        for gn in gt_nodes:
            gid = gn["object_id"]
            if gid in used_gt:
                continue
            gc = gt_colour_map.get(gid, "")
            if gc == pc:
                mapping[pn["id"]] = gid
                used_gt.add(gid)
                break
    return mapping


# ─── Evaluation ──────────────────────────────────────────────────────────────

DIRECTION_CORRECTION = 0.08


def _compute_derived_direction(pn: dict) -> str:
    """Compute velocity direction from position_norm - position_norm_first delta."""
    pos_last = pn.get("position_norm", {})
    pos_first = pn.get("position_norm_first", {})
    lx = _safe_float(pos_last.get("x"), 0.5)
    ly = _safe_float(pos_last.get("y"), 0.5)
    fx = _safe_float(pos_first.get("x"), lx)
    fy = _safe_float(pos_first.get("y"), ly)
    dx = lx - fx
    dy = ly - fy
    dist = math.sqrt(dx * dx + dy * dy)
    if dist < 0.02:
        return "stationary"
    dirs = []
    if abs(dx) > 0.01:
        dirs.append("rightward" if dx > 0 else "leftward")
    if abs(dy) > 0.01:
        dirs.append("downward" if dy > 0 else "upward")
    return " and ".join(dirs) if dirs else "stationary"


def _apply_correction(pn: dict, correction: float) -> tuple:
    """Apply directional correction to position_norm, return corrected (x, y)."""
    pos_last = pn.get("position_norm", {})
    pos_first = pn.get("position_norm_first", {})
    lx = _safe_float(pos_last.get("x"), 0.5)
    ly = _safe_float(pos_last.get("y"), 0.5)
    fx = _safe_float(pos_first.get("x"), lx)
    fy = _safe_float(pos_first.get("y"), ly)
    dx = lx - fx
    dy = ly - fy
    dist = math.sqrt(dx * dx + dy * dy)
    if dist < 0.02:
        return lx, ly
    ux, uy = dx / dist, dy / dist
    cx = max(0.0, min(1.0, lx + correction * ux))
    cy = max(0.0, min(1.0, ly + correction * uy))
    return cx, cy


def _check_direction(gt_dir: str, pred_dir: str) -> bool:
    if gt_dir == "stationary":
        return pred_dir == "stationary"
    gt_c = set(gt_dir.replace(" and ", " ").split())
    pred_c = set(pred_dir.replace(" and ", " ").split())
    gt_c.discard("")
    pred_c.discard("")
    if gt_c and pred_c:
        return len(gt_c & pred_c) > 0
    return False


def evaluate_prediction(pred_sg, gt_sg, gt_attrs):
    pred_nodes = pred_sg.get("nodes", [])
    gt_nodes = gt_sg.get("nodes", [])
    mapping = build_colour_mapping(pred_nodes, gt_nodes, gt_attrs)

    results = {
        "num_pred_objects": len(pred_nodes),
        "num_gt_objects": len(gt_nodes),
        "num_matched": len(mapping),
        "object_results": [],
    }

    counts = {k: 0 for k in [
        "motion", "direction_vlm", "direction_derived", "speed", "pos_x", "pos_y",
    ]}
    norm_l2_errors = []
    corrected_l2_errors = []
    total = 0

    pred_map = {n["id"]: n for n in pred_nodes}

    for pred_id, gt_id in mapping.items():
        pn = pred_map[pred_id]
        gn = next(n for n in gt_nodes if n["object_id"] == gt_id)

        gt_vel = gn.get("velocity_3d", [0, 0, 0])
        gt_spd = gn.get("speed", 0.0)
        gt_pos = gn.get("position_3d", [0, 0, 0])

        gt_dir = vel3d_to_image_dir(gt_vel)
        gt_mag = gt_speed_bucket(gt_spd)
        gt_moving = gt_spd >= 0.05
        gt_qpos = pos3d_to_qualitative(gt_pos)
        gt_norm = pos3d_to_image_norm(gt_pos)

        pred_dir_vlm = pn.get("velocity_direction", "stationary").lower().strip()
        pred_dir_derived = _compute_derived_direction(pn)
        pred_mag = pn.get("velocity_magnitude", "zero").lower().strip()
        pred_state = pn.get("state", "stationary").lower().strip()
        pred_pos = pn.get("position", {})
        pred_px = pred_pos.get("x", "center").lower().strip()
        pred_py = pred_pos.get("y", "middle").lower().strip()

        pred_norm_raw = pn.get("position_norm", {})
        pred_nx = _safe_float(pred_norm_raw.get("x"), 0.5)
        pred_ny = _safe_float(pred_norm_raw.get("y"), 0.5)

        corr_x, corr_y = _apply_correction(pn, DIRECTION_CORRECTION)

        pred_moving = pred_state in ("moving", "rolling", "sliding", "bouncing", "colliding")
        motion_ok = pred_moving == gt_moving

        dir_vlm_ok = _check_direction(gt_dir, pred_dir_vlm)
        dir_derived_ok = _check_direction(gt_dir, pred_dir_derived)

        speed_ok = pred_mag == gt_mag
        px_ok = pred_px == gt_qpos["x"]
        py_ok = pred_py == gt_qpos["y"]

        norm_l2 = math.sqrt((pred_nx - gt_norm["x"])**2 + (pred_ny - gt_norm["y"])**2)
        corrected_l2 = math.sqrt((corr_x - gt_norm["x"])**2 + (corr_y - gt_norm["y"])**2)
        norm_l2_errors.append(norm_l2)
        corrected_l2_errors.append(corrected_l2)

        counts["motion"] += int(motion_ok)
        counts["direction_vlm"] += int(dir_vlm_ok)
        counts["direction_derived"] += int(dir_derived_ok)
        counts["speed"] += int(speed_ok)
        counts["pos_x"] += int(px_ok)
        counts["pos_y"] += int(py_ok)
        total += 1

        results["object_results"].append({
            "pred_id": pred_id,
            "gt_id": gt_id,
            "motion_correct": motion_ok,
            "gt_state": "moving" if gt_moving else "stationary",
            "pred_state": pred_state,
            "direction_vlm_correct": dir_vlm_ok,
            "direction_derived_correct": dir_derived_ok,
            "gt_direction": gt_dir,
            "pred_direction_vlm": pred_dir_vlm,
            "pred_direction_derived": pred_dir_derived,
            "magnitude_correct": speed_ok,
            "gt_magnitude": gt_mag,
            "pred_magnitude": pred_mag,
            "pos_x_correct": px_ok,
            "pos_y_correct": py_ok,
            "gt_pos_qual": gt_qpos,
            "pred_pos_qual": {"x": pred_px, "y": pred_py},
            "gt_pos_norm": gt_norm,
            "pred_pos_norm": {"x": round(pred_nx, 4), "y": round(pred_ny, 4)},
            "corrected_pos_norm": {"x": round(corr_x, 4), "y": round(corr_y, 4)},
            "norm_l2_error": round(norm_l2, 4),
            "corrected_l2_error": round(corrected_l2, 4),
            "gt_speed_raw": gt_spd,
            "gt_vel_raw": gt_vel,
            "gt_pos_raw": gt_pos,
        })

    n = max(total, 1)
    results["motion_accuracy"] = counts["motion"] / n
    results["direction_vlm_accuracy"] = counts["direction_vlm"] / n
    results["direction_derived_accuracy"] = counts["direction_derived"] / n
    results["speed_accuracy"] = counts["speed"] / n
    results["pos_x_accuracy"] = counts["pos_x"] / n
    results["pos_y_accuracy"] = counts["pos_y"] / n
    results["norm_l2_mean"] = float(np.mean(norm_l2_errors)) if norm_l2_errors else 1.0
    results["norm_l2_median"] = float(np.median(norm_l2_errors)) if norm_l2_errors else 1.0
    results["corrected_l2_mean"] = float(np.mean(corrected_l2_errors)) if corrected_l2_errors else 1.0
    results["corrected_l2_median"] = float(np.median(corrected_l2_errors)) if corrected_l2_errors else 1.0

    return results


def _safe_float(v, default=0.5):
    if v is None:
        return default
    try:
        return float(v)
    except (ValueError, TypeError):
        return default


# ─── Direct VLM call with custom prompt ──────────────────────────────────────

def vlm_extract_with_norm_prompt(
    vlm_backend,
    frames: list,
    attr_summary: str,
    frame_id: int,
) -> dict:
    """Call VLM with the normalised-coordinate prompt."""
    from modules.model_backends import extract_json

    n = len(frames)
    prompt = PROMPT_NORM
    prompt = prompt.replace("{num_context_frames}", str(n))
    prompt = prompt.replace("{current_frame_index}", str(n))
    prompt = prompt.replace("{attribute_db_summary}", attr_summary)

    raw = vlm_backend.generate(text_prompt=prompt, images=list(frames))
    sg = extract_json(raw)
    sg.setdefault("frame_id", frame_id)
    return sg


def make_attr_summary(gt_attrs):
    lines = []
    for obj in gt_attrs.get("objects", []):
        line = (
            f"- {obj['object_id']}: {obj.get('color', '?')} sphere | "
            f"mass_rank={obj.get('mass_rank', '?')}"
        )
        lines.append(line)
    return "\n".join(lines) if lines else "No prior attribute data available."


# ─── Main ────────────────────────────────────────────────────────────────────

def run_test(
    data_root: str,
    vlm_cfg: dict,
    resolutions: List[int],
    window_size: int = 30,
    num_samples: int = 10,
    eval_frame_indices: Optional[List[int]] = None,
    output_dir: str = "outputs/m3_test_v2",
    seed: int = 42,
):
    from modules.model_backends import create_vlm_backend

    random.seed(seed)
    np.random.seed(seed)

    root = Path(data_root) / "ballsCF"
    sample_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if num_samples < len(sample_dirs):
        sample_dirs = random.sample(sample_dirs, num_samples)

    logger.info("Selected %d samples, window=%d, resolutions=%s",
                len(sample_dirs), window_size, resolutions)

    os.makedirs(output_dir, exist_ok=True)

    vlm = create_vlm_backend(vlm_cfg)
    logger.info("VLM loaded.\n")

    if eval_frame_indices is None:
        eval_frame_indices = [30, 50, 75, 100, 120]

    # Pre-load all samples
    samples = []
    for sd in sample_dirs:
        samples.append(load_sample(sd))

    all_results = {
        "config": {
            "resolutions": resolutions,
            "window_size": window_size,
            "num_samples": num_samples,
            "eval_frame_indices": eval_frame_indices,
            "vlm_model": vlm_cfg.get("local", {}).get("model_name", "?"),
        },
        "per_resolution": {},
    }

    for res in resolutions:
        logger.info("=" * 70)
        logger.info("RESOLUTION = %d x %d", res, res)
        logger.info("=" * 70)

        res_results = []

        for si, sample in enumerate(samples):
            sample_id = sample["meta"].get("sample_id", sample_dirs[si].name)
            frames_orig = sample["frames"]
            sgs_ab = sample["scene_graphs_ab"]
            gt_attrs = sample["attribute_gt"]
            n_frames = len(frames_orig)
            attr_summary = make_attr_summary(gt_attrs)

            # Resize if needed
            orig_size = frames_orig[0].size[0]
            if res != orig_size:
                frames = [f.resize((res, res), Image.LANCZOS) for f in frames_orig]
            else:
                frames = frames_orig

            logger.info(
                "\n  [%d/%d] Sample %s: %d frames (%dx%d → %dx%d)",
                si + 1, len(samples), sample_id, n_frames,
                orig_size, orig_size, res, res,
            )

            for fi in eval_frame_indices:
                if fi >= n_frames or fi < window_size:
                    continue

                context = frames[fi - window_size:fi]
                gt_sg = gt_at_frame(sgs_ab, fi)
                if gt_sg is None:
                    continue

                logger.info("    Frame %d (ctx [%d:%d], %d imgs, %dx%d)...",
                            fi, fi - window_size, fi, len(context), res, res)

                t0 = time.time()
                try:
                    pred_sg = vlm_extract_with_norm_prompt(
                        vlm, context, attr_summary, frame_id=fi,
                    )
                except Exception as e:
                    logger.error("    VLM failed: %s", e)
                    pred_sg = {"nodes": [], "edges": []}
                elapsed = time.time() - t0

                ev = evaluate_prediction(pred_sg, gt_sg, gt_attrs)
                ev["sample_id"] = sample_id
                ev["frame_idx"] = fi
                ev["resolution"] = res
                ev["elapsed_sec"] = round(elapsed, 2)
                res_results.append(ev)

                logger.info(
                    "    → match=%d/%d  mot=%.0f%%  dir_vlm=%.0f%%  dir_delta=%.0f%%  "
                    "L2=%.3f  L2_corr=%.3f  (%.1fs)",
                    ev["num_matched"], ev["num_gt_objects"],
                    ev["motion_accuracy"] * 100,
                    ev["direction_vlm_accuracy"] * 100,
                    ev["direction_derived_accuracy"] * 100,
                    ev["norm_l2_mean"],
                    ev["corrected_l2_mean"],
                    elapsed,
                )

        agg = _aggregate(res_results)
        all_results["per_resolution"][str(res)] = {
            "aggregate": agg,
            "details": res_results,
        }

        logger.info("\n  --- Resolution %d Aggregate ---", res)
        for k, v in agg.items():
            logger.info("    %s: %.4f", k, v)

    all_results["comparison"] = _compare(all_results)

    out_path = Path(output_dir) / "m3_v2_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info("\nResults saved to %s", out_path)

    _print_summary(all_results)


# ─── Aggregation & Summary ───────────────────────────────────────────────────

def _aggregate(results):
    if not results:
        return {}
    keys = [
        "motion_accuracy", "direction_vlm_accuracy", "direction_derived_accuracy",
        "speed_accuracy", "pos_x_accuracy", "pos_y_accuracy",
        "norm_l2_mean", "corrected_l2_mean",
    ]
    agg = {}
    for k in keys:
        vals = [r[k] for r in results if k in r]
        if vals:
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals))

    all_l2 = []
    all_corr_l2 = []
    for r in results:
        for obj in r.get("object_results", []):
            all_l2.append(obj.get("norm_l2_error", 1.0))
            all_corr_l2.append(obj.get("corrected_l2_error", 1.0))
    if all_l2:
        agg["norm_l2_all_mean"] = float(np.mean(all_l2))
        agg["norm_l2_all_median"] = float(np.median(all_l2))
        agg["norm_l2_all_p90"] = float(np.percentile(all_l2, 90))
    if all_corr_l2:
        agg["corrected_l2_all_mean"] = float(np.mean(all_corr_l2))
        agg["corrected_l2_all_median"] = float(np.median(all_corr_l2))
        agg["corrected_l2_all_p90"] = float(np.percentile(all_corr_l2, 90))

    matched = [r["num_matched"] for r in results]
    agg["detection_rate"] = float(np.sum(matched)) / max(float(np.sum([r["num_gt_objects"] for r in results])), 1)
    agg["num_evaluations"] = len(results)
    agg["avg_elapsed_sec"] = float(np.mean([r.get("elapsed_sec", 0) for r in results]))
    return agg


def _compare(all_results):
    metrics = [
        "motion_accuracy_mean",
        "direction_vlm_accuracy_mean", "direction_derived_accuracy_mean",
        "speed_accuracy_mean",
        "pos_x_accuracy_mean", "pos_y_accuracy_mean",
        "norm_l2_all_mean", "norm_l2_all_median",
        "corrected_l2_all_mean", "corrected_l2_all_median",
        "detection_rate", "avg_elapsed_sec",
    ]
    table = {}
    for res, data in all_results.get("per_resolution", {}).items():
        agg = data.get("aggregate", {})
        table[res] = {m: agg.get(m, 0.0) for m in metrics}
    return table


def _print_summary(all_results):
    comp = all_results.get("comparison", {})
    if not comp:
        return

    print("\n" + "=" * 95)
    print("M3 V2 TEST — DIRECTION FROM POSITION DELTA + DIRECTIONAL CORRECTION")
    print("=" * 95)

    header = f"{'Metric':<38}"
    res_keys = sorted(comp.keys(), key=lambda x: int(x))
    for rk in res_keys:
        header += f"  {rk:>6}px"
    print(header)
    print("-" * 95)

    display = [
        ("motion_accuracy_mean", "Motion (mov/stat)"),
        ("direction_vlm_accuracy_mean", "Direction (VLM visual guess)"),
        ("direction_derived_accuracy_mean", "Direction (pos delta) ★NEW"),
        ("speed_accuracy_mean", "Speed bucket accuracy"),
        ("pos_x_accuracy_mean", "Position X (qualitative)"),
        ("pos_y_accuracy_mean", "Position Y (qualitative)"),
        ("norm_l2_all_mean", "L2 error (raw, mean)"),
        ("norm_l2_all_median", "L2 error (raw, median)"),
        ("corrected_l2_all_mean", "L2 error (corrected, mean) ★NEW"),
        ("corrected_l2_all_median", "L2 error (corrected, median) ★NEW"),
        ("detection_rate", "Object detection rate"),
        ("avg_elapsed_sec", "Avg time per eval (sec)"),
    ]

    for key, label in display:
        row = f"{label:<38}"
        for rk in res_keys:
            val = comp[rk].get(key, 0.0)
            if "sec" in key:
                row += f"  {val:>7.1f}"
            elif "l2" in key.lower():
                row += f"  {val:>7.4f}"
            else:
                row += f"  {val:>6.1%}"
        print(row)

    print("=" * 95)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="M3 VLM test v2: resolution ablation + normalised coordinates."
    )
    parser.add_argument("--data_root", type=str, default="data/processed/cophy3")
    parser.add_argument("--config", type=str, default="configs/baseline_cophy.yaml")
    parser.add_argument("--resolutions", type=int, nargs="+", default=[112, 256, 512])
    parser.add_argument("--window_size", type=int, default=30)
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--eval_frames", type=int, nargs="+", default=[30, 50, 75, 100, 120])
    parser.add_argument("--output_dir", type=str, default="outputs/m3_test_v2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_level", type=str, default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    import yaml
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    run_test(
        data_root=args.data_root,
        vlm_cfg=cfg.get("vlm", {}),
        resolutions=args.resolutions,
        window_size=args.window_size,
        num_samples=args.num_samples,
        eval_frame_indices=args.eval_frames,
        output_dir=args.output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
