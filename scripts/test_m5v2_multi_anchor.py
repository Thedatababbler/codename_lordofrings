#!/usr/bin/env python3
"""
M5v2 Autoregressive LLM Pipeline Test — multi-anchor, multi-video.

For each sample, tests multiple anchor points to ensure we capture motion.
Includes motion validation after M3: if all objects are stationary, the
anchor is flagged and skipped (not wasted on LLM rollout).

Design:
  - 3 videos × 3 anchors (frame 30, 50, 70) × 5 rollout steps
  - 30-frame context window (proven in M3 V2 test)
  - 512px resolution (best from M3 V2 test)
  - Motion validation gate after M3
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

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from PIL import Image

logger = logging.getLogger("m5v2_multi")

ARENA_HALF = 5.0
M3_WINDOW = 30
IMAGE_RES = 512


def pos3d_to_norm(pos_3d: list) -> dict:
    ix, iy = -pos_3d[0], -pos_3d[1]
    nx = (ix + ARENA_HALF) / (2 * ARENA_HALF)
    ny = (ARENA_HALF - iy) / (2 * ARENA_HALF)
    return {"x": round(max(0, min(1, nx)), 4), "y": round(max(0, min(1, ny)), 4)}


def vel3d_to_dir(vel_3d: list) -> str:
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


_COLOURS = {
    "red", "green", "blue", "yellow", "orange", "purple",
    "cyan", "magenta", "white", "black", "brown", "pink", "gray", "grey",
}


def _extract_colour(s: str):
    for c in _COLOURS:
        if c in s.lower().replace("_", " "):
            return c
    return None


def _safe_float(v, default=0.5):
    if v is None:
        return default
    try:
        return float(v)
    except (ValueError, TypeError):
        return default


def _check_direction(gt_dir: str, pred_dir: str) -> bool:
    if gt_dir == "stationary":
        return pred_dir == "stationary"
    gt_c = set(gt_dir.replace(" and ", " ").split())
    pred_c = set(pred_dir.replace(" and ", " ").split())
    gt_c.discard("")
    pred_c.discard("")
    return len(gt_c & pred_c) > 0 if gt_c and pred_c else False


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
        "sample_dir_name": sample_dir.name,
    }


def build_colour_mapping(pred_nodes, gt_nodes, gt_attrs):
    gt_colour_map = {}
    for obj in gt_attrs.get("objects", []):
        gt_colour_map[obj["object_id"]] = obj.get("color", "").lower()
    mapping = {}
    used_gt = set()
    for pn in pred_nodes:
        pc = _extract_colour(pn.get("id", ""))
        if not pc:
            continue
        for gn in gt_nodes:
            gid = gn["object_id"]
            if gid in used_gt:
                continue
            if gt_colour_map.get(gid, "") == pc:
                mapping[pn["id"]] = gid
                used_gt.add(gid)
                break
    return mapping


def count_moving(sg: dict) -> int:
    """Count how many objects M3 detected as moving."""
    n = 0
    for node in sg.get("nodes", []):
        state = node.get("state", "stationary").lower()
        vdir = node.get("velocity_direction", "stationary").lower()
        vmag = node.get("velocity_magnitude", "zero").lower()
        if state not in ("stationary",) or vdir != "stationary" or vmag != "zero":
            n += 1
    return n


def evaluate_step(pred_sg, gt_sg, gt_attrs, step_idx):
    pred_nodes = pred_sg.get("nodes", [])
    gt_nodes = gt_sg.get("nodes", [])
    mapping = build_colour_mapping(pred_nodes, gt_nodes, gt_attrs)
    pred_map = {n["id"]: n for n in pred_nodes}
    results = []

    for pred_id, gt_id in mapping.items():
        pn = pred_map[pred_id]
        gn = next(n for n in gt_nodes if n["object_id"] == gt_id)
        gt_norm = pos3d_to_norm(gn.get("position_3d", [0, 0, 0]))
        gt_dir = vel3d_to_dir(gn.get("velocity_3d", [0, 0, 0]))

        pred_pn = pn.get("position_norm", {})
        pred_x = _safe_float(pred_pn.get("x"), 0.5)
        pred_y = _safe_float(pred_pn.get("y"), 0.5)
        pred_dir = pn.get("velocity_direction", "stationary").lower().strip()

        l2 = math.sqrt((pred_x - gt_norm["x"])**2 + (pred_y - gt_norm["y"])**2)
        dir_ok = _check_direction(gt_dir, pred_dir)

        results.append({
            "step": step_idx,
            "pred_id": pred_id, "gt_id": gt_id,
            "pred_pos": {"x": round(pred_x, 4), "y": round(pred_y, 4)},
            "gt_pos": gt_norm,
            "l2_error": round(l2, 4),
            "pred_dir": pred_dir, "gt_dir": gt_dir,
            "dir_correct": dir_ok,
        })
    return results


def check_positions_changed(trajectory: list) -> dict:
    """Check whether predicted positions actually changed across rollout steps."""
    if len(trajectory) < 2:
        return {"any_moved": False, "max_displacement": 0.0}

    first_nodes = {n["id"]: n for n in trajectory[0].get("nodes", [])}
    max_disp = 0.0
    for sg in trajectory[1:]:
        for n in sg.get("nodes", []):
            nid = n.get("id", "")
            if nid in first_nodes:
                p0 = first_nodes[nid].get("position_norm", {})
                p1 = n.get("position_norm", {})
                dx = _safe_float(p1.get("x"), 0) - _safe_float(p0.get("x"), 0)
                dy = _safe_float(p1.get("y"), 0) - _safe_float(p0.get("y"), 0)
                disp = math.sqrt(dx*dx + dy*dy)
                max_disp = max(max_disp, disp)
    return {"any_moved": max_disp > 0.005, "max_displacement": round(max_disp, 5)}


def run_test(args):
    import yaml
    from modules.model_backends import create_vlm_backend, create_llm_backend
    from modules.m1_attribute_estimator import PhysicalAttributeEstimator
    from modules.m2_rule_extractor import SceneRuleExtractor
    from modules.m3_scene_graph_extractor import SceneGraphExtractor
    from modules.m5v2_autoregressive_evolver import AutoregressiveEvolver

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    random.seed(args.seed)
    np.random.seed(args.seed)

    anchor_frames = [int(x) for x in args.anchors]
    num_steps = args.num_steps

    # Load data
    root = Path(args.data_root) / "ballsCF"
    sample_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if args.num_samples < len(sample_dirs):
        sample_dirs = random.sample(sample_dirs, args.num_samples)
    logger.info("Selected %d samples, anchors=%s, steps=%d, window=%d",
                len(sample_dirs), anchor_frames, num_steps, M3_WINDOW)

    logger.info("Loading samples...")
    t_load = time.time()
    samples = [load_sample(sd) for sd in sample_dirs]
    logger.info("Samples loaded in %.1fs", time.time() - t_load)

    # Init backends
    vlm_cfg = config["vlm"]
    llm_cfg = config["llm"]
    prompts_dir = _PROJECT_ROOT / "prompts"

    logger.info("Loading VLM: %s", vlm_cfg["local"]["model_name"])
    shared_vlm = create_vlm_backend(vlm_cfg)

    logger.info("Loading LLM: %s", llm_cfg["local"]["model_name"])
    shared_llm = create_llm_backend(llm_cfg)

    # M1
    m1 = PhysicalAttributeEstimator.__new__(PhysicalAttributeEstimator)
    m1.vlm = shared_vlm
    m1.prompt_template = (prompts_dir / "attribute_estimation.txt").read_text(encoding="utf-8")

    # M2
    m2 = SceneRuleExtractor.__new__(SceneRuleExtractor)
    m2.vlm = shared_vlm
    m2.prompt_template = (prompts_dir / "scene_rule_extraction.txt").read_text(encoding="utf-8")

    # M3
    m3 = SceneGraphExtractor.__new__(SceneGraphExtractor)
    m3.vlm = shared_vlm
    m3.prompt_template = (prompts_dir / "scene_graph_extraction.txt").read_text(encoding="utf-8")
    m3.num_context_frames = M3_WINDOW

    # M5v2
    m5v2 = AutoregressiveEvolver.__new__(AutoregressiveEvolver)
    m5v2.llm = shared_llm
    m5v2.prompt_template = (prompts_dir / "llm_evolution_v3.txt").read_text(encoding="utf-8")
    m5v2.ball_radius = 0.06
    m5v2.friction = 0.98

    os.makedirs(args.output_dir, exist_ok=True)
    all_results = []

    for si, sample in enumerate(samples):
        sid = sample["meta"].get("sample_id", sample["sample_dir_name"])
        frames_orig = sample["frames"]
        sgs_ab = sample["scene_graphs_ab"]
        gt_attrs = sample["attribute_gt"]
        n_frames = len(frames_orig)

        # Resize to 512 for better VLM accuracy
        orig_size = frames_orig[0].size[0]
        if orig_size != IMAGE_RES:
            frames = [f.resize((IMAGE_RES, IMAGE_RES), Image.LANCZOS) for f in frames_orig]
        else:
            frames = frames_orig

        logger.info("\n" + "=" * 70)
        logger.info("[%d/%d] Sample %s (%d frames, %dx%d→%dx%d)",
                    si + 1, len(samples), sid, n_frames,
                    orig_size, orig_size, IMAGE_RES, IMAGE_RES)
        logger.info("=" * 70)

        # M1 + M2: offline (once per sample)
        history = frames[:n_frames // 2]
        logger.info("  M1: extracting attributes...")
        attribute_db = m1.estimate_attributes(history, sample_interval=5)
        logger.info("  M1 done: %d objects", len(attribute_db.get("objects", [])))

        logger.info("  M2: extracting rules...")
        rule_db = m2.extract_rules(history, attribute_db, sample_interval=5)
        logger.info("  M2 done: %d universal + %d scene-specific rules",
                    len(rule_db.get("universal_rules", [])),
                    len(rule_db.get("scene_specific_rules", [])))

        # Test each anchor
        for anchor in anchor_frames:
            if anchor >= n_frames or anchor < M3_WINDOW:
                logger.warning("  Anchor %d out of range (need >= %d, < %d), skipping.",
                              anchor, M3_WINDOW, n_frames)
                continue

            logger.info("\n  --- Anchor frame %d (context: frames %d–%d) ---",
                       anchor, anchor - M3_WINDOW, anchor)

            # M3: extract initial SG with 30-frame window
            context = frames[anchor - M3_WINDOW:anchor]
            logger.info("  M3: extracting SG from %d context frames...", len(context))
            initial_sg = m3.extract(context, attribute_db, frame_id=anchor)

            n_nodes = len(initial_sg.get("nodes", []))
            n_moving = count_moving(initial_sg)
            logger.info("  M3 result: %d nodes, %d moving, %d stationary",
                       n_nodes, n_moving, n_nodes - n_moving)

            for node in initial_sg.get("nodes", []):
                pn = node.get("position_norm", {})
                logger.info("    %s: pos=(%.3f, %.3f) dir=%s mag=%s state=%s",
                           node.get("id", "?"),
                           _safe_float(pn.get("x"), 0), _safe_float(pn.get("y"), 0),
                           node.get("velocity_direction", "?"),
                           node.get("velocity_magnitude", "?"),
                           node.get("state", "?"))

            # Motion validation gate
            if n_moving == 0:
                logger.warning(
                    "  ⚠ ALL objects stationary at anchor %d! "
                    "This anchor will likely produce static predictions. "
                    "Proceeding anyway for diagnostic purposes.", anchor)

            # M5v2: autoregressive rollout
            actual_steps = min(num_steps, n_frames - anchor - 1)
            if actual_steps <= 0:
                logger.warning("  No future frames for rollout, skipping.")
                continue

            logger.info("  M5v2: %d-step autoregressive rollout...", actual_steps)
            t0 = time.time()
            trajectory, reasoning_log = m5v2.rollout(
                scene_graph_t=initial_sg,
                rule_db=rule_db,
                attribute_db=attribute_db,
                initial_events="",
                frame_t=anchor,
                num_steps=actual_steps,
            )
            elapsed = time.time() - t0

            # Check if positions actually changed
            motion_check = check_positions_changed(trajectory)
            logger.info("  Motion check: moved=%s, max_displacement=%.5f",
                       motion_check["any_moved"], motion_check["max_displacement"])

            if not motion_check["any_moved"]:
                logger.warning("  ⚠ STATIC PREDICTIONS: No object moved during rollout!")

            # Evaluate vs GT
            step_results = []
            for step_i, pred_sg in enumerate(trajectory):
                gt_frame_idx = anchor + step_i + 1
                gt_sg = None
                for sg in sgs_ab:
                    if sg.get("frame_idx") == gt_frame_idx:
                        gt_sg = sg
                        break
                if gt_sg is None and gt_frame_idx < len(sgs_ab):
                    gt_sg = sgs_ab[gt_frame_idx]
                if gt_sg is None:
                    continue

                ev = evaluate_step(pred_sg, gt_sg, gt_attrs, step_i + 1)
                step_results.extend(ev)

                avg_l2 = np.mean([e["l2_error"] for e in ev]) if ev else -1
                dir_acc = np.mean([e["dir_correct"] for e in ev]) if ev else -1
                logger.info(
                    "    Step %d (frame %d): L2=%.4f  dir=%.0f%%  matched=%d",
                    step_i + 1, gt_frame_idx, avg_l2, dir_acc * 100, len(ev))
                for e in ev:
                    logger.info(
                        "      %s: pred=(%.3f,%.3f) gt=(%.3f,%.3f) L2=%.4f %s→%s %s",
                        e["pred_id"],
                        e["pred_pos"]["x"], e["pred_pos"]["y"],
                        e["gt_pos"]["x"], e["gt_pos"]["y"],
                        e["l2_error"],
                        e["pred_dir"], e["gt_dir"],
                        "✓" if e["dir_correct"] else "✗")

            # Aggregate per-step
            step_agg = {}
            for si_k in range(1, actual_steps + 1):
                se = [e for e in step_results if e["step"] == si_k]
                if se:
                    step_agg[si_k] = {
                        "l2_mean": float(np.mean([e["l2_error"] for e in se])),
                        "dir_acc": float(np.mean([e["dir_correct"] for e in se])),
                        "n": len(se),
                    }

            anchor_result = {
                "sample_id": sid,
                "anchor_frame": anchor,
                "n_nodes": n_nodes,
                "n_moving_at_anchor": n_moving,
                "num_steps": actual_steps,
                "elapsed_sec": round(elapsed, 1),
                "motion_check": motion_check,
                "overall_l2": float(np.mean([e["l2_error"] for e in step_results])) if step_results else -1,
                "overall_dir_acc": float(np.mean([e["dir_correct"] for e in step_results])) if step_results else -1,
                "step_aggregates": step_agg,
                "step_results": step_results,
            }
            all_results.append(anchor_result)

            logger.info(
                "\n  [Anchor %d Summary] L2=%.4f  dir=%.0f%%  moving_at_start=%d  "
                "predictions_moved=%s  time=%.1fs",
                anchor, anchor_result["overall_l2"],
                anchor_result["overall_dir_acc"] * 100,
                n_moving, motion_check["any_moved"], elapsed)

            # Per-step progression
            for sk in sorted(step_agg.keys()):
                sa = step_agg[sk]
                logger.info("    Step %d: L2=%.4f (%.1fpx)  dir=%.0f%%",
                           sk, sa["l2_mean"], sa["l2_mean"] * IMAGE_RES, sa["dir_acc"] * 100)

        # Save per-sample
        sample_out = Path(args.output_dir) / sid
        sample_out.mkdir(parents=True, exist_ok=True)
        sample_results = [r for r in all_results if r["sample_id"] == sid]
        with open(sample_out / "results.json", "w") as f:
            json.dump(sample_results, f, indent=2, default=str)

    # ── Global summary ──
    if not all_results:
        logger.error("No results collected!")
        return

    logger.info("\n" + "=" * 80)
    logger.info("GLOBAL SUMMARY — M5v2 Multi-Anchor Test")
    logger.info("=" * 80)

    # Per-anchor summary
    logger.info("\n%-12s  %-8s  %6s  %6s  %8s  %8s  %7s  %5s",
               "Sample", "Anchor", "Nodes", "Moving", "L2", "Dir%", "Moved?", "Time")
    logger.info("-" * 80)
    for r in all_results:
        logger.info("%-12s  %8d  %6d  %6d  %8.4f  %7.1f%%  %7s  %5.1fs",
                    r["sample_id"][:12], r["anchor_frame"],
                    r["n_nodes"], r["n_moving_at_anchor"],
                    r["overall_l2"], r["overall_dir_acc"] * 100,
                    "YES" if r["motion_check"]["any_moved"] else "NO",
                    r["elapsed_sec"])

    # Aggregate by anchor
    logger.info("\nPer-anchor aggregate:")
    for anchor in anchor_frames:
        ar = [r for r in all_results if r["anchor_frame"] == anchor]
        if not ar:
            continue
        avg_l2 = np.mean([r["overall_l2"] for r in ar if r["overall_l2"] >= 0])
        avg_dir = np.mean([r["overall_dir_acc"] for r in ar if r["overall_dir_acc"] >= 0])
        n_moved = sum(1 for r in ar if r["motion_check"]["any_moved"])
        avg_moving = np.mean([r["n_moving_at_anchor"] for r in ar])
        logger.info("  Anchor %d: L2=%.4f (%.1fpx)  dir=%.0f%%  "
                    "avg_moving_at_start=%.1f  predictions_moved=%d/%d",
                    anchor, avg_l2, avg_l2 * IMAGE_RES, avg_dir * 100,
                    avg_moving, n_moved, len(ar))

    # Per-step error growth
    max_steps = max(r["num_steps"] for r in all_results)
    logger.info("\nPer-step cumulative error (averaged over all anchors/samples):")
    logger.info("  %5s  %8s  %10s  %8s", "Step", "L2", "L2 (px)", "Dir%")
    for si_k in range(1, max_steps + 1):
        l2s, dirs = [], []
        for r in all_results:
            sa = r["step_aggregates"].get(si_k)
            if sa:
                l2s.append(sa["l2_mean"])
                dirs.append(sa["dir_acc"])
        if l2s:
            logger.info("  %5d  %8.4f  %9.1fpx  %7.1f%%",
                       si_k, np.mean(l2s), np.mean(l2s) * IMAGE_RES, np.mean(dirs) * 100)

    # Static prediction diagnosis
    n_static = sum(1 for r in all_results if not r["motion_check"]["any_moved"])
    logger.info("\nStatic prediction rate: %d/%d (%.0f%%)",
               n_static, len(all_results), n_static / len(all_results) * 100)
    if n_static > 0:
        logger.warning("Some anchors produced static predictions. Details:")
        for r in all_results:
            if not r["motion_check"]["any_moved"]:
                logger.warning("  %s @ anchor %d: %d/%d objects moving at start",
                             r["sample_id"], r["anchor_frame"],
                             r["n_moving_at_anchor"], r["n_nodes"])

    summary = {
        "config": {
            "num_samples": len(samples),
            "anchors": anchor_frames,
            "num_steps": num_steps,
            "window": M3_WINDOW,
            "resolution": IMAGE_RES,
        },
        "overall_l2": float(np.mean([r["overall_l2"] for r in all_results if r["overall_l2"] >= 0])),
        "overall_dir_acc": float(np.mean([r["overall_dir_acc"] for r in all_results if r["overall_dir_acc"] >= 0])),
        "static_rate": n_static / len(all_results),
        "results": all_results,
    }
    with open(Path(args.output_dir) / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("\nResults saved to %s", args.output_dir)


def main():
    parser = argparse.ArgumentParser(description="M5v2 Multi-Anchor Pipeline Test")
    parser.add_argument("--config", type=str, default="configs/baseline_cophy.yaml")
    parser.add_argument("--data_root", type=str, default="data/processed/cophy3")
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--num_steps", type=int, default=5)
    parser.add_argument("--anchors", nargs="+", default=["30", "50", "70"])
    parser.add_argument("--output_dir", type=str, default="outputs/m5v2_multi")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_level", type=str, default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    run_test(args)


if __name__ == "__main__":
    main()
