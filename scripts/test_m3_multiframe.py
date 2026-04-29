#!/usr/bin/env python3
"""
M3 Multi-Frame VLM Prediction Accuracy Test.

Tests how well the VLM (M3 scene graph extractor) can infer object motion
from multiple input frames, compared against CoPhy ground-truth annotations.

Evaluation axes:
  - Motion state: moving vs stationary classification
  - Velocity direction: qualitative direction agreement
  - Velocity magnitude: speed bucket accuracy (fast/medium/slow/zero)
  - Position: qualitative position agreement (left/center/right x top/middle/bottom)

Tested across sliding windows of 10, 20, and 30 frames.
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)


# ─── GT Loading ──────────────────────────────────────────────────────────────

def load_sample(sample_dir: Path) -> dict:
    """Load a CoPhy sample: frames + GT annotations."""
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


def gt_at_frame(sg_ab: list, frame_idx: int) -> Optional[dict]:
    """Get ground-truth scene graph at a specific frame index."""
    for sg in sg_ab:
        if sg.get("frame_idx") == frame_idx:
            return sg
    if 0 <= frame_idx < len(sg_ab):
        return sg_ab[frame_idx]
    return None


# ─── GT → Qualitative Conversion ────────────────────────────────────────────

_DIRECTION_LABELS = {
    (1, 0): "rightward",
    (-1, 0): "leftward",
    (0, 1): "forward",
    (0, -1): "backward",
    (1, 1): "rightward and forward",
    (1, -1): "rightward and backward",
    (-1, 1): "leftward and forward",
    (-1, -1): "leftward and backward",
}


def gt_velocity_direction(vel_3d: list) -> str:
    """Convert 3D velocity vector to qualitative direction label."""
    vx, vy = vel_3d[0], vel_3d[1]
    speed = math.sqrt(vx ** 2 + vy ** 2)
    if speed < 0.05:
        return "stationary"
    sx = 1 if vx > 0.1 else (-1 if vx < -0.1 else 0)
    sy = 1 if vy > 0.1 else (-1 if vy < -0.1 else 0)
    return _DIRECTION_LABELS.get((sx, sy), "moving")


def gt_speed_bucket(speed: float) -> str:
    if speed < 0.05:
        return "zero"
    if speed < 0.5:
        return "slow"
    if speed < 2.0:
        return "medium"
    return "fast"


def gt_position_qualitative(pos_3d: list, arena_range: float = 5.0) -> dict:
    """Convert 3D position to qualitative left/center/right, top/middle/bottom.

    CoPhy ballsCF arena is roughly [-5, 5] in X and Y.
    We map X → left/center/right, Y → top/middle/bottom.
    Note: CoPhy Y increases 'forward' (away from camera), so higher Y = top.
    """
    x, y = pos_3d[0], pos_3d[1]
    half = arena_range

    if x < -half / 3:
        qx = "left"
    elif x > half / 3:
        qx = "right"
    else:
        qx = "center"

    if y > half / 3:
        qy = "top"
    elif y < -half / 3:
        qy = "bottom"
    else:
        qy = "middle"

    return {"x": qx, "y": qy}


def gt_motion_state(speed: float) -> str:
    return "moving" if speed >= 0.05 else "stationary"


# ─── Prediction ↔ GT Matching ────────────────────────────────────────────────

_COLOUR_WORDS = {
    "red", "green", "blue", "yellow", "orange", "purple",
    "cyan", "magenta", "white", "black", "brown", "pink", "gray", "grey",
}


def extract_colour(s: str) -> Optional[str]:
    s_lower = s.lower().replace("_", " ").replace("-", " ")
    for c in _COLOUR_WORDS:
        if c in s_lower:
            return c
    return None


def build_colour_mapping(
    pred_nodes: list, gt_nodes: list, gt_attrs: dict
) -> Dict[str, str]:
    """Map predicted node IDs to GT object IDs via colour matching."""
    gt_colour_map: Dict[str, str] = {}
    for obj in gt_attrs.get("objects", []):
        gt_colour_map[obj["object_id"]] = obj.get("color", "").lower()

    mapping: Dict[str, str] = {}
    used_gt: set = set()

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


# ─── Evaluation Metrics ──────────────────────────────────────────────────────

def evaluate_prediction(
    pred_sg: dict,
    gt_sg: dict,
    gt_attrs: dict,
) -> Dict[str, Any]:
    """Compare one predicted SG against one GT SG.

    Returns per-object and aggregate accuracy metrics.
    """
    pred_nodes = pred_sg.get("nodes", [])
    gt_nodes = gt_sg.get("nodes", [])
    mapping = build_colour_mapping(pred_nodes, gt_nodes, gt_attrs)

    results = {
        "num_pred_objects": len(pred_nodes),
        "num_gt_objects": len(gt_nodes),
        "num_matched": len(mapping),
        "object_results": [],
    }

    motion_correct = 0
    direction_correct = 0
    speed_correct = 0
    pos_x_correct = 0
    pos_y_correct = 0
    total_matched = 0

    pred_map = {n["id"]: n for n in pred_nodes}

    for pred_id, gt_id in mapping.items():
        pn = pred_map[pred_id]
        gn = next(n for n in gt_nodes if n["object_id"] == gt_id)

        gt_vel = gn.get("velocity_3d", [0, 0, 0])
        gt_spd = gn.get("speed", 0.0)
        gt_pos = gn.get("position_3d", [0, 0, 0])

        gt_dir = gt_velocity_direction(gt_vel)
        gt_mag = gt_speed_bucket(gt_spd)
        gt_state = gt_motion_state(gt_spd)
        gt_qpos = gt_position_qualitative(gt_pos)

        pred_dir = pn.get("velocity_direction", "stationary").lower().strip()
        pred_mag = pn.get("velocity_magnitude", "zero").lower().strip()
        pred_state = pn.get("state", "stationary").lower().strip()
        pred_pos = pn.get("position", {})
        pred_px = pred_pos.get("x", "center").lower().strip()
        pred_py = pred_pos.get("y", "middle").lower().strip()

        is_motion_correct = (
            (pred_state in ("moving", "rolling", "sliding", "bouncing", "colliding"))
            == (gt_state == "moving")
        )

        is_dir_correct = False
        if gt_dir == "stationary":
            is_dir_correct = pred_dir == "stationary"
        else:
            gt_components = set(gt_dir.replace(" and ", ",").replace(",", " ").split())
            pred_components = set(pred_dir.replace(" and ", ",").replace(",", " ").split())
            gt_components.discard("")
            pred_components.discard("")
            if gt_components and pred_components:
                is_dir_correct = len(gt_components & pred_components) > 0

        is_speed_correct = pred_mag == gt_mag

        is_px_correct = pred_px == gt_qpos["x"]
        is_py_correct = pred_py == gt_qpos["y"]

        motion_correct += int(is_motion_correct)
        direction_correct += int(is_dir_correct)
        speed_correct += int(is_speed_correct)
        pos_x_correct += int(is_px_correct)
        pos_y_correct += int(is_py_correct)
        total_matched += 1

        results["object_results"].append({
            "pred_id": pred_id,
            "gt_id": gt_id,
            "gt_color": gt_attrs.get("objects", [{}])[0].get("color", "?"),
            "gt_direction": gt_dir,
            "pred_direction": pred_dir,
            "direction_correct": is_dir_correct,
            "gt_magnitude": gt_mag,
            "pred_magnitude": pred_mag,
            "magnitude_correct": is_speed_correct,
            "gt_state": gt_state,
            "pred_state": pred_state,
            "motion_correct": is_motion_correct,
            "gt_pos": gt_qpos,
            "pred_pos": {"x": pred_px, "y": pred_py},
            "pos_x_correct": is_px_correct,
            "pos_y_correct": is_py_correct,
            "gt_speed_raw": gt_spd,
            "gt_vel_raw": gt_vel,
            "gt_pos_raw": gt_pos,
        })

    if total_matched > 0:
        results["motion_accuracy"] = motion_correct / total_matched
        results["direction_accuracy"] = direction_correct / total_matched
        results["speed_accuracy"] = speed_correct / total_matched
        results["pos_x_accuracy"] = pos_x_correct / total_matched
        results["pos_y_accuracy"] = pos_y_correct / total_matched
    else:
        results["motion_accuracy"] = 0.0
        results["direction_accuracy"] = 0.0
        results["speed_accuracy"] = 0.0
        results["pos_x_accuracy"] = 0.0
        results["pos_y_accuracy"] = 0.0

    return results


# ─── Main Test Runner ────────────────────────────────────────────────────────

def run_test(
    data_root: str,
    vlm_cfg: dict,
    window_sizes: List[int],
    num_samples: int = 10,
    eval_frame_indices: Optional[List[int]] = None,
    output_dir: str = "outputs/m3_test",
    seed: int = 42,
):
    """Run the M3 multi-frame accuracy test."""
    from modules.m3_scene_graph_extractor import SceneGraphExtractor
    from modules.model_backends import extract_json

    random.seed(seed)
    np.random.seed(seed)

    root = Path(data_root) / "ballsCF"
    sample_dirs = sorted([d for d in root.iterdir() if d.is_dir()])

    if num_samples < len(sample_dirs):
        sample_dirs = random.sample(sample_dirs, num_samples)

    logger.info("Selected %d samples for testing.", len(sample_dirs))

    os.makedirs(output_dir, exist_ok=True)

    all_results: Dict[str, Any] = {
        "config": {
            "window_sizes": window_sizes,
            "num_samples": num_samples,
            "eval_frame_indices": eval_frame_indices,
            "vlm_model": vlm_cfg.get("local", {}).get("model_name", "?"),
        },
        "per_window": {},
    }

    vlm_extractor = SceneGraphExtractor(vlm_cfg, num_context_frames=max(window_sizes))
    logger.info("VLM loaded. Starting tests...\n")

    if eval_frame_indices is None:
        eval_frame_indices = [30, 50, 75, 100, 120]

    for ws in window_sizes:
        logger.info("=" * 60)
        logger.info("WINDOW SIZE = %d frames", ws)
        logger.info("=" * 60)

        window_results = []

        for si, sample_dir in enumerate(sample_dirs):
            sample = load_sample(sample_dir)
            sample_id = sample["meta"].get("sample_id", sample_dir.name)
            frames = sample["frames"]
            sgs_ab = sample["scene_graphs_ab"]
            gt_attrs = sample["attribute_gt"]
            n_frames = len(frames)

            logger.info(
                "\n  [%d/%d] Sample %s: %d frames, %d GT scene graphs",
                si + 1, len(sample_dirs), sample_id, n_frames, len(sgs_ab),
            )

            dummy_attr_db = {
                "objects": [
                    {
                        "object_id": obj["object_id"],
                        "visual_description": f"{obj.get('color', '?')} sphere",
                        "attributes": {
                            "mass_rank": obj.get("mass_rank", "?"),
                            "material": "simulated",
                            "elasticity": "unknown",
                        },
                    }
                    for obj in gt_attrs.get("objects", [])
                ]
            }

            for fi in eval_frame_indices:
                if fi >= n_frames:
                    continue
                if fi < ws:
                    continue

                context_start = fi - ws
                context_end = fi
                context_frames = frames[context_start:context_end]

                gt_sg = gt_at_frame(sgs_ab, fi)
                if gt_sg is None:
                    logger.warning("    No GT for frame %d, skipping.", fi)
                    continue

                logger.info(
                    "    Frame %d (context [%d:%d], %d imgs)...",
                    fi, context_start, context_end, len(context_frames),
                )

                t0 = time.time()
                try:
                    pred_sg = vlm_extractor.extract(
                        context_frames, dummy_attr_db, frame_id=fi,
                    )
                except Exception as e:
                    logger.error("    VLM extraction failed: %s", e)
                    pred_sg = {"nodes": [], "edges": []}
                elapsed = time.time() - t0

                eval_result = evaluate_prediction(pred_sg, gt_sg, gt_attrs)
                eval_result["sample_id"] = sample_id
                eval_result["frame_idx"] = fi
                eval_result["window_size"] = ws
                eval_result["context_range"] = [context_start, context_end]
                eval_result["elapsed_sec"] = round(elapsed, 2)

                window_results.append(eval_result)

                logger.info(
                    "    → matched=%d/%d  motion=%.0f%%  dir=%.0f%%  speed=%.0f%%  "
                    "pos_x=%.0f%%  pos_y=%.0f%%  (%.1fs)",
                    eval_result["num_matched"],
                    eval_result["num_gt_objects"],
                    eval_result["motion_accuracy"] * 100,
                    eval_result["direction_accuracy"] * 100,
                    eval_result["speed_accuracy"] * 100,
                    eval_result["pos_x_accuracy"] * 100,
                    eval_result["pos_y_accuracy"] * 100,
                    elapsed,
                )

        agg = aggregate_window_results(window_results)
        all_results["per_window"][str(ws)] = {
            "aggregate": agg,
            "details": window_results,
        }

        logger.info("\n  --- Window %d Aggregate ---", ws)
        for k, v in agg.items():
            logger.info("    %s: %.4f", k, v)

    comparison = compare_windows(all_results)
    all_results["comparison"] = comparison

    out_path = Path(output_dir) / "m3_test_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info("\nResults saved to %s", out_path)

    print_summary(all_results)


def aggregate_window_results(results: list) -> dict:
    """Compute mean metrics across all eval points for one window size."""
    if not results:
        return {}
    keys = [
        "motion_accuracy", "direction_accuracy", "speed_accuracy",
        "pos_x_accuracy", "pos_y_accuracy",
    ]
    agg = {}
    for k in keys:
        vals = [r[k] for r in results if k in r]
        if vals:
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals))

    matched = [r["num_matched"] for r in results]
    gt_objs = [r["num_gt_objects"] for r in results]
    agg["avg_matched_objects"] = float(np.mean(matched))
    agg["avg_gt_objects"] = float(np.mean(gt_objs))
    agg["detection_rate"] = float(np.sum(matched)) / max(float(np.sum(gt_objs)), 1)
    agg["num_evaluations"] = len(results)
    agg["avg_elapsed_sec"] = float(np.mean([r.get("elapsed_sec", 0) for r in results]))
    return agg


def compare_windows(all_results: dict) -> dict:
    """Create a comparison table across window sizes."""
    metrics = [
        "motion_accuracy_mean", "direction_accuracy_mean",
        "speed_accuracy_mean", "pos_x_accuracy_mean", "pos_y_accuracy_mean",
        "detection_rate", "avg_elapsed_sec",
    ]
    table = {}
    for ws, data in all_results.get("per_window", {}).items():
        agg = data.get("aggregate", {})
        table[ws] = {m: agg.get(m, 0.0) for m in metrics}
    return table


def print_summary(all_results: dict):
    """Print a human-readable comparison table."""
    comp = all_results.get("comparison", {})
    if not comp:
        return

    print("\n" + "=" * 80)
    print("M3 MULTI-FRAME VLM PREDICTION ACCURACY TEST — SUMMARY")
    print("=" * 80)

    header = f"{'Metric':<30}"
    ws_keys = sorted(comp.keys(), key=lambda x: int(x))
    for ws in ws_keys:
        header += f"  W={ws:>3}"
    print(header)
    print("-" * 80)

    display_metrics = [
        ("motion_accuracy_mean", "Motion (moving/static)"),
        ("direction_accuracy_mean", "Direction accuracy"),
        ("speed_accuracy_mean", "Speed bucket accuracy"),
        ("pos_x_accuracy_mean", "Position X accuracy"),
        ("pos_y_accuracy_mean", "Position Y accuracy"),
        ("detection_rate", "Object detection rate"),
        ("avg_elapsed_sec", "Avg time per eval (sec)"),
    ]

    for metric_key, label in display_metrics:
        row = f"{label:<30}"
        for ws in ws_keys:
            val = comp[ws].get(metric_key, 0.0)
            if "sec" in metric_key:
                row += f"  {val:>6.1f}"
            else:
                row += f"  {val:>5.1%}"
            
        print(row)

    print("=" * 80)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Test M3 VLM multi-frame scene graph extraction accuracy."
    )
    parser.add_argument(
        "--data_root", type=str,
        default="data/processed/cophy3",
        help="Root of preprocessed CoPhy data.",
    )
    parser.add_argument(
        "--config", type=str,
        default="configs/baseline_cophy.yaml",
        help="Config file with VLM settings.",
    )
    parser.add_argument(
        "--window_sizes", type=int, nargs="+",
        default=[10, 20, 30],
        help="Context window sizes to test.",
    )
    parser.add_argument(
        "--num_samples", type=int, default=10,
        help="Number of CoPhy samples to test.",
    )
    parser.add_argument(
        "--eval_frames", type=int, nargs="+",
        default=[30, 50, 75, 100, 120],
        help="Frame indices at which to evaluate.",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="outputs/m3_multiframe_test",
        help="Output directory.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
    )
    parser.add_argument(
        "--log_level", type=str, default="INFO",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    import yaml
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    vlm_cfg = cfg.get("vlm", {})

    run_test(
        data_root=args.data_root,
        vlm_cfg=vlm_cfg,
        window_sizes=args.window_sizes,
        num_samples=args.num_samples,
        eval_frame_indices=args.eval_frames,
        output_dir=args.output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
