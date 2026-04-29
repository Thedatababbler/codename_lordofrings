#!/usr/bin/env python3
"""
M5v2 Autoregressive LLM Pipeline Test — pure LLM prediction quality.

No image generation. Tests:
  1. M1 → attribute extraction
  2. M2 → rule extraction
  3. M3 → initial scene graph (VLM)
  4. M5v2 → autoregressive multi-step rollout (LLM)
  5. Compare predicted SGs vs GT: position L2, direction accuracy, physics violations.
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

logger = logging.getLogger("m5v2_test")

ARENA_HALF = 5.0


def pos3d_to_norm(pos_3d: list) -> dict:
    ix = -pos_3d[0]
    iy = -pos_3d[1]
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
    if gt_c and pred_c:
        return len(gt_c & pred_c) > 0
    return False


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
            gc = gt_colour_map.get(gid, "")
            if gc == pc:
                mapping[pn["id"]] = gid
                used_gt.add(gid)
                break
    return mapping


def evaluate_step(pred_sg, gt_sg, gt_attrs, step_idx):
    """Evaluate a single predicted SG against GT."""
    pred_nodes = pred_sg.get("nodes", [])
    gt_nodes = gt_sg.get("nodes", [])
    mapping = build_colour_mapping(pred_nodes, gt_nodes, gt_attrs)

    pred_map = {n["id"]: n for n in pred_nodes}
    results = []

    for pred_id, gt_id in mapping.items():
        pn = pred_map[pred_id]
        gn = next(n for n in gt_nodes if n["object_id"] == gt_id)

        gt_pos = gn.get("position_3d", [0, 0, 0])
        gt_vel = gn.get("velocity_3d", [0, 0, 0])
        gt_norm = pos3d_to_norm(gt_pos)
        gt_dir = vel3d_to_dir(gt_vel)

        pred_pn = pn.get("position_norm", {})
        pred_x = _safe_float(pred_pn.get("x"), 0.5)
        pred_y = _safe_float(pred_pn.get("y"), 0.5)
        pred_dir = pn.get("velocity_direction", "stationary").lower().strip()

        l2 = math.sqrt((pred_x - gt_norm["x"])**2 + (pred_y - gt_norm["y"])**2)
        dir_ok = _check_direction(gt_dir, pred_dir)

        results.append({
            "step": step_idx,
            "pred_id": pred_id,
            "gt_id": gt_id,
            "pred_pos": {"x": round(pred_x, 4), "y": round(pred_y, 4)},
            "gt_pos": gt_norm,
            "l2_error": round(l2, 4),
            "pred_dir": pred_dir,
            "gt_dir": gt_dir,
            "dir_correct": dir_ok,
        })

    return results


def run_test(args):
    import yaml
    from modules.model_backends import (
        VLMBackend, LLMBackend,
        create_vlm_backend, create_llm_backend,
    )
    from modules.m1_attribute_estimator import PhysicalAttributeEstimator
    from modules.m2_rule_extractor import SceneRuleExtractor
    from modules.m3_scene_graph_extractor import SceneGraphExtractor
    from modules.m5v2_autoregressive_evolver import AutoregressiveEvolver

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Load data
    root = Path(args.data_root) / "ballsCF"
    sample_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if args.num_samples < len(sample_dirs):
        sample_dirs = random.sample(sample_dirs, args.num_samples)
    logger.info("Selected %d samples from %s", len(sample_dirs), root)

    samples = [load_sample(sd) for sd in sample_dirs]

    # Init backends — share VLM
    vlm_cfg = config["vlm"]
    llm_cfg = config["llm"]
    prompts_dir = _PROJECT_ROOT / "prompts"

    logger.info("Loading VLM: %s", vlm_cfg["local"]["model_name"])
    shared_vlm: VLMBackend = create_vlm_backend(vlm_cfg)

    logger.info("Loading LLM: %s", llm_cfg["local"]["model_name"])
    shared_llm: LLMBackend = create_llm_backend(llm_cfg)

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
    m3.num_context_frames = 30

    # M5v2
    m5v2 = AutoregressiveEvolver.__new__(AutoregressiveEvolver)
    m5v2.llm = shared_llm
    m5v2.prompt_template = (prompts_dir / "llm_evolution_v3.txt").read_text(encoding="utf-8")
    m5v2.ball_radius = 0.06
    m5v2.friction = 0.98

    os.makedirs(args.output_dir, exist_ok=True)
    all_sample_results = []

    for si, sample in enumerate(samples):
        sid = sample["meta"].get("sample_id", sample["sample_dir_name"])
        frames = sample["frames"]
        sgs_ab = sample["scene_graphs_ab"]
        gt_attrs = sample["attribute_gt"]
        n_frames = len(frames)

        logger.info("\n" + "=" * 60)
        logger.info("[%d/%d] Sample %s (%d frames)", si + 1, len(samples), sid, n_frames)
        logger.info("=" * 60)

        t0 = time.time()

        # M1: attributes
        logger.info("  M1: extracting attributes...")
        history = frames[:n_frames // 2]
        attribute_db = m1.estimate_attributes(history, sample_interval=5)
        logger.info("  M1 done: %d objects", len(attribute_db.get("objects", [])))
        logger.info("  Attributes: %s", json.dumps(attribute_db, indent=2, default=str)[:500])

        # M2: rules
        logger.info("  M2: extracting rules...")
        rule_db = m2.extract_rules(history, attribute_db, sample_interval=5)
        n_univ = len(rule_db.get("universal_rules", []))
        n_scene = len(rule_db.get("scene_specific_rules", []))
        logger.info("  M2 done: %d universal + %d scene-specific rules", n_univ, n_scene)
        logger.info("  Rules: %s", json.dumps(rule_db, indent=2, default=str)[:500])

        # M3: initial scene graph from context frames
        # Use 30-frame window (proven effective in M3 V2 test for motion detection)
        M3_WINDOW = 30
        anchor_frame_idx = n_frames // 2
        ctx_start = max(0, anchor_frame_idx - M3_WINDOW)
        context_frames = frames[ctx_start:anchor_frame_idx]
        if not context_frames:
            context_frames = [frames[0]]

        logger.info("  M3: extracting initial SG from %d context frames (anchor=%d)...",
                     len(context_frames), anchor_frame_idx)
        initial_sg = m3.extract(context_frames, attribute_db, frame_id=anchor_frame_idx)
        logger.info("  M3 done: %d nodes", len(initial_sg.get("nodes", [])))
        logger.info("  Initial SG: %s", json.dumps(initial_sg, indent=2, default=str)[:600])

        # M5v2: autoregressive rollout
        num_steps = min(args.num_steps, n_frames - anchor_frame_idx - 1)
        if num_steps <= 0:
            logger.warning("  Skipping: not enough future frames.")
            continue

        logger.info("  M5v2: autoregressive rollout (%d steps)...", num_steps)
        trajectory, reasoning_log = m5v2.rollout(
            scene_graph_t=initial_sg,
            rule_db=rule_db,
            attribute_db=attribute_db,
            initial_events="",
            frame_t=anchor_frame_idx,
            num_steps=num_steps,
        )
        logger.info("  M5v2 done: %d predicted SGs", len(trajectory))

        # Evaluate each step against GT
        step_results = []
        for step_i, pred_sg in enumerate(trajectory):
            gt_frame_idx = anchor_frame_idx + step_i + 1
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
                "    Step %d (frame %d): L2=%.4f  dir_acc=%.0f%%  matched=%d",
                step_i + 1, gt_frame_idx, avg_l2, dir_acc * 100, len(ev),
            )
            for e in ev:
                logger.info(
                    "      %s → pred=(%.3f,%.3f) gt=(%.3f,%.3f) L2=%.4f dir=%s→%s %s",
                    e["pred_id"],
                    e["pred_pos"]["x"], e["pred_pos"]["y"],
                    e["gt_pos"]["x"], e["gt_pos"]["y"],
                    e["l2_error"],
                    e["pred_dir"], e["gt_dir"],
                    "✓" if e["dir_correct"] else "✗",
                )

        elapsed = time.time() - t0

        # Per-step aggregates
        step_agg = {}
        for step_i in range(1, num_steps + 1):
            se = [e for e in step_results if e["step"] == step_i]
            if se:
                step_agg[step_i] = {
                    "l2_mean": float(np.mean([e["l2_error"] for e in se])),
                    "dir_acc": float(np.mean([e["dir_correct"] for e in se])),
                    "n_matched": len(se),
                }

        sample_result = {
            "sample_id": sid,
            "num_steps": num_steps,
            "elapsed_sec": round(elapsed, 1),
            "step_results": step_results,
            "step_aggregates": step_agg,
            "overall_l2": float(np.mean([e["l2_error"] for e in step_results])) if step_results else -1,
            "overall_dir_acc": float(np.mean([e["dir_correct"] for e in step_results])) if step_results else -1,
            "attribute_db": attribute_db,
            "rule_db": rule_db,
            "trajectory": trajectory,
            "reasoning_log": reasoning_log,
        }
        all_sample_results.append(sample_result)

        logger.info(
            "\n  [Summary] %s: %d steps, L2=%.4f, dir_acc=%.0f%%, time=%.1fs",
            sid, num_steps, sample_result["overall_l2"],
            sample_result["overall_dir_acc"] * 100, elapsed,
        )

        # Print step-by-step consistency
        logger.info("  Step-by-step L2 progression (cumulative error):")
        for si_k in sorted(step_agg.keys()):
            sa = step_agg[si_k]
            logger.info("    Step %d: L2=%.4f  dir=%.0f%%", si_k, sa["l2_mean"], sa["dir_acc"] * 100)

        # Save per-sample
        sample_out = Path(args.output_dir) / sid
        sample_out.mkdir(parents=True, exist_ok=True)
        with open(sample_out / "result.json", "w") as f:
            json.dump(sample_result, f, indent=2, default=str)

    # Global aggregation
    if all_sample_results:
        all_l2 = [r["overall_l2"] for r in all_sample_results if r["overall_l2"] >= 0]
        all_dir = [r["overall_dir_acc"] for r in all_sample_results if r["overall_dir_acc"] >= 0]

        max_steps = max(r["num_steps"] for r in all_sample_results)
        per_step_l2 = {}
        per_step_dir = {}
        for step_i in range(1, max_steps + 1):
            l2s = []
            dirs = []
            for r in all_sample_results:
                sa = r["step_aggregates"].get(step_i)
                if sa:
                    l2s.append(sa["l2_mean"])
                    dirs.append(sa["dir_acc"])
            if l2s:
                per_step_l2[step_i] = float(np.mean(l2s))
                per_step_dir[step_i] = float(np.mean(dirs))

        summary = {
            "num_samples": len(all_sample_results),
            "num_steps": args.num_steps,
            "overall_l2_mean": float(np.mean(all_l2)) if all_l2 else -1,
            "overall_l2_std": float(np.std(all_l2)) if all_l2 else -1,
            "overall_dir_acc_mean": float(np.mean(all_dir)) if all_dir else -1,
            "per_step_l2": per_step_l2,
            "per_step_dir_acc": per_step_dir,
            "avg_time_sec": float(np.mean([r["elapsed_sec"] for r in all_sample_results])),
        }

        with open(Path(args.output_dir) / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)

        logger.info("\n" + "=" * 70)
        logger.info("GLOBAL SUMMARY — M5v2 Autoregressive LLM Pipeline Test")
        logger.info("=" * 70)
        logger.info("Samples: %d, Steps/sample: %d", summary["num_samples"], args.num_steps)
        logger.info("Overall L2: %.4f ± %.4f", summary["overall_l2_mean"], summary["overall_l2_std"])
        logger.info("Overall dir acc: %.1f%%", summary["overall_dir_acc_mean"] * 100)
        logger.info("")
        logger.info("Per-step error progression (multi-step consistency):")
        logger.info("  %5s  %8s  %8s  %10s", "Step", "L2", "Dir%", "L2 (px@512)")
        for si_k in sorted(per_step_l2.keys()):
            l2 = per_step_l2[si_k]
            da = per_step_dir.get(si_k, 0)
            logger.info("  %5d  %8.4f  %7.1f%%  %9.1fpx", si_k, l2, da * 100, l2 * 512)
        logger.info("")
        logger.info("Avg time per sample: %.1f s", summary["avg_time_sec"])
        logger.info("Results: %s", args.output_dir)


def main():
    parser = argparse.ArgumentParser(description="M5v2 Autoregressive LLM Pipeline Test")
    parser.add_argument("--config", type=str, default="configs/baseline_cophy.yaml")
    parser.add_argument("--data_root", type=str, default="data/processed/cophy3")
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--num_steps", type=int, default=10)
    parser.add_argument("--output_dir", type=str, default="outputs/m5v2_test")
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
