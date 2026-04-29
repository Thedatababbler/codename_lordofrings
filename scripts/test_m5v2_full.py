#!/usr/bin/env python3
"""
M5v2 Full Evaluation — comprehensive test across multiple videos, anchors, steps.

Supports parallel execution: use --worker_id and --num_workers to split videos.
Each worker loads its own model set on its own GPUs.

Test matrix per video:
  - 3 anchors (30, 50, 70)
  - 10 rollout steps (report both @5 and @10)
  - 30-frame context window, 512px resolution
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

logger = logging.getLogger("m5v2_full")

ARENA_HALF = 5.0
M3_WINDOW = 30
IMAGE_RES = 512

_COLOURS = {
    "red", "green", "blue", "yellow", "orange", "purple",
    "cyan", "magenta", "white", "black", "brown", "pink", "gray", "grey",
}


def pos3d_to_norm(p):
    ix, iy = -p[0], -p[1]
    return {
        "x": round(max(0, min(1, (ix + ARENA_HALF) / (2 * ARENA_HALF))), 4),
        "y": round(max(0, min(1, (ARENA_HALF - iy) / (2 * ARENA_HALF))), 4),
    }


def vel3d_to_dir(v):
    vx, vy = -v[0], -v[1]
    spd = math.sqrt(vx**2 + vy**2)
    if spd < 0.05:
        return "stationary"
    d = []
    if abs(vx) > 0.1: d.append("rightward" if vx > 0 else "leftward")
    if abs(vy) > 0.1: d.append("upward" if vy > 0 else "downward")
    return " and ".join(d) if d else "stationary"


def _f(v, default=0.5):
    try: return float(v) if v is not None else default
    except: return default


def _colour(s):
    for c in _COLOURS:
        if c in s.lower().replace("_", " "):
            return c
    return None


def _dir_match(gt, pred):
    if gt == "stationary": return pred == "stationary"
    gc = set(gt.replace(" and ", " ").split()) - {""}
    pc = set(pred.replace(" and ", " ").split()) - {""}
    return bool(gc & pc) if gc and pc else False


def load_sample(d: Path):
    data = json.loads((d / "sample.json").read_text())
    frames = [Image.open(p).convert("RGB") for p in sorted((d / "frames").glob("*.png"))]
    return {
        "meta": data.get("meta", {}),
        "frames": frames,
        "attribute_gt": data.get("attribute_gt", {}),
        "scene_graphs_ab": data.get("scene_graphs_ab", []),
        "name": d.name,
    }


def colour_map(pred_nodes, gt_nodes, gt_attrs):
    gcm = {o["object_id"]: o.get("color", "").lower() for o in gt_attrs.get("objects", [])}
    mp, used = {}, set()
    for pn in pred_nodes:
        pc = _colour(pn.get("id", ""))
        if not pc: continue
        for gn in gt_nodes:
            gid = gn["object_id"]
            if gid not in used and gcm.get(gid) == pc:
                mp[pn["id"]] = gid; used.add(gid); break
    return mp


def count_moving(sg):
    return sum(1 for n in sg.get("nodes", [])
               if n.get("state", "stationary").lower() not in ("stationary",)
               or n.get("velocity_direction", "stationary").lower() != "stationary"
               or n.get("velocity_magnitude", "zero").lower() != "zero")


def eval_step(pred_sg, gt_sg, gt_attrs, step_i):
    pnodes = pred_sg.get("nodes", [])
    gnodes = gt_sg.get("nodes", [])
    mp = colour_map(pnodes, gnodes, gt_attrs)
    pm = {n["id"]: n for n in pnodes}
    results = []
    for pid, gid in mp.items():
        pn = pm[pid]
        gn = next(n for n in gnodes if n["object_id"] == gid)
        gp = pos3d_to_norm(gn.get("position_3d", [0, 0, 0]))
        gd = vel3d_to_dir(gn.get("velocity_3d", [0, 0, 0]))
        pp = pn.get("position_norm", {})
        px, py = _f(pp.get("x")), _f(pp.get("y"))
        pd = pn.get("velocity_direction", "stationary").lower().strip()
        l2 = math.sqrt((px - gp["x"])**2 + (py - gp["y"])**2)
        results.append({
            "step": step_i, "pred_id": pid, "gt_id": gid,
            "pred_pos": {"x": round(px, 4), "y": round(py, 4)}, "gt_pos": gp,
            "l2": round(l2, 4), "pred_dir": pd, "gt_dir": gd,
            "dir_ok": _dir_match(gd, pd),
        })
    return results


def positions_changed(traj):
    if len(traj) < 2: return False, 0.0
    first = {n["id"]: n for n in traj[0].get("nodes", [])}
    mx = 0.0
    for sg in traj[1:]:
        for n in sg.get("nodes", []):
            nid = n.get("id", "")
            if nid in first:
                p0, p1 = first[nid].get("position_norm", {}), n.get("position_norm", {})
                d = math.sqrt((_f(p1.get("x")) - _f(p0.get("x")))**2 +
                              (_f(p1.get("y")) - _f(p0.get("y")))**2)
                mx = max(mx, d)
    return mx > 0.005, round(mx, 5)


def run(args):
    import yaml
    from modules.model_backends import create_vlm_backend, create_llm_backend
    from modules.m1_attribute_estimator import PhysicalAttributeEstimator
    from modules.m2_rule_extractor import SceneRuleExtractor
    from modules.m3_scene_graph_extractor import SceneGraphExtractor
    from modules.m5v2_autoregressive_evolver import AutoregressiveEvolver

    with open(args.config) as f:
        config = yaml.safe_load(f)

    random.seed(args.seed)
    np.random.seed(args.seed)

    anchors = [int(x) for x in args.anchors]
    prompts_dir = _PROJECT_ROOT / "prompts"

    # Discover and split videos across workers
    root = Path(args.data_root) / "ballsCF"
    all_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    random.shuffle(all_dirs)
    all_dirs = all_dirs[:args.total_samples]

    my_dirs = [d for i, d in enumerate(all_dirs) if i % args.num_workers == args.worker_id]
    logger.info("Worker %d/%d: assigned %d/%d videos, anchors=%s, steps=%d",
                args.worker_id, args.num_workers, len(my_dirs), len(all_dirs),
                anchors, args.num_steps)

    # Load models
    vlm_cfg, llm_cfg = config["vlm"], config["llm"]
    logger.info("Loading VLM...")
    vlm = create_vlm_backend(vlm_cfg)
    logger.info("Loading LLM...")
    llm = create_llm_backend(llm_cfg)

    m1 = PhysicalAttributeEstimator.__new__(PhysicalAttributeEstimator)
    m1.vlm = vlm
    m1.prompt_template = (prompts_dir / "attribute_estimation.txt").read_text(encoding="utf-8")

    m2 = SceneRuleExtractor.__new__(SceneRuleExtractor)
    m2.vlm = vlm
    m2.prompt_template = (prompts_dir / "scene_rule_extraction.txt").read_text(encoding="utf-8")

    m3 = SceneGraphExtractor.__new__(SceneGraphExtractor)
    m3.vlm = vlm
    m3.prompt_template = (prompts_dir / "scene_graph_extraction.txt").read_text(encoding="utf-8")
    m3.num_context_frames = M3_WINDOW

    m5 = AutoregressiveEvolver.__new__(AutoregressiveEvolver)
    m5.llm = llm
    m5.prompt_template = (prompts_dir / "llm_evolution_v3.txt").read_text(encoding="utf-8")
    m5.ball_radius = 0.06
    m5.friction = 0.98

    os.makedirs(args.output_dir, exist_ok=True)
    all_results = []

    for vi, sd in enumerate(my_dirs):
        sample = load_sample(sd)
        sid = sample["meta"].get("sample_id", sample["name"])
        frames_raw = sample["frames"]
        sgs_ab = sample["scene_graphs_ab"]
        gt_attrs = sample["attribute_gt"]
        nf = len(frames_raw)

        sz = frames_raw[0].size[0]
        frames = ([f.resize((IMAGE_RES, IMAGE_RES), Image.LANCZOS) for f in frames_raw]
                  if sz != IMAGE_RES else frames_raw)

        logger.info("\n" + "=" * 70)
        logger.info("[W%d %d/%d] %s (%d frames, %d→%dpx)",
                    args.worker_id, vi + 1, len(my_dirs), sid, nf, sz, IMAGE_RES)

        # M1 + M2 (once per video)
        t0 = time.time()
        history = frames[:nf // 2]
        logger.info("  M1...")
        attr_db = m1.estimate_attributes(history, sample_interval=5)
        logger.info("  M2...")
        rule_db = m2.extract_rules(history, attr_db, sample_interval=5)
        offline_time = time.time() - t0
        logger.info("  M1+M2 done (%.1fs): %d objects, %d+%d rules",
                    offline_time, len(attr_db.get("objects", [])),
                    len(rule_db.get("universal_rules", [])),
                    len(rule_db.get("scene_specific_rules", [])))

        for anchor in anchors:
            if anchor >= nf or anchor < M3_WINDOW:
                logger.warning("  Anchor %d out of range, skip.", anchor)
                continue

            logger.info("\n  ── Anchor %d (ctx %d–%d) ──", anchor, anchor - M3_WINDOW, anchor)

            # M3
            ctx = frames[anchor - M3_WINDOW:anchor]
            t1 = time.time()
            sg0 = m3.extract(ctx, attr_db, frame_id=anchor)
            m3_time = time.time() - t1
            nm = count_moving(sg0)
            nn = len(sg0.get("nodes", []))
            logger.info("  M3 (%.1fs): %d nodes, %d moving", m3_time, nn, nm)
            for n in sg0.get("nodes", []):
                p = n.get("position_norm", {})
                logger.info("    %s (%.3f,%.3f) %s %s %s",
                           n.get("id", "?"), _f(p.get("x")), _f(p.get("y")),
                           n.get("velocity_direction", "?"),
                           n.get("velocity_magnitude", "?"),
                           n.get("state", "?"))

            if nm == 0:
                logger.warning("  ⚠ ALL STATIONARY at anchor %d", anchor)

            # M5v2 rollout
            actual_steps = min(args.num_steps, nf - anchor - 1)
            if actual_steps <= 0:
                continue

            logger.info("  M5v2: %d steps...", actual_steps)
            t2 = time.time()
            traj, rlogs = m5.rollout(sg0, rule_db, attr_db, "", anchor, actual_steps)
            m5_time = time.time() - t2

            moved, max_disp = positions_changed(traj)
            logger.info("  M5v2 (%.1fs): moved=%s disp=%.4f", m5_time, moved, max_disp)

            # Evaluate
            step_data = []
            for si, psg in enumerate(traj):
                gfi = anchor + si + 1
                gsg = None
                for sg in sgs_ab:
                    if sg.get("frame_idx") == gfi:
                        gsg = sg; break
                if gsg is None and gfi < len(sgs_ab):
                    gsg = sgs_ab[gfi]
                if gsg is None:
                    continue
                ev = eval_step(psg, gsg, gt_attrs, si + 1)
                step_data.extend(ev)

                avg_l2 = np.mean([e["l2"] for e in ev]) if ev else -1
                dacc = np.mean([e["dir_ok"] for e in ev]) if ev else -1
                logger.info("    Step %2d: L2=%.4f (%.1fpx) dir=%.0f%% [%d matched]",
                           si + 1, avg_l2, avg_l2 * IMAGE_RES, dacc * 100, len(ev))

            # Aggregate @5 and @10
            def _agg(data, max_step):
                sd = [e for e in data if e["step"] <= max_step]
                if not sd: return {"l2": -1, "dir": -1, "n": 0}
                return {
                    "l2": float(np.mean([e["l2"] for e in sd])),
                    "dir": float(np.mean([e["dir_ok"] for e in sd])),
                    "n": len(sd),
                }

            per_step = {}
            for s in range(1, actual_steps + 1):
                se = [e for e in step_data if e["step"] == s]
                if se:
                    per_step[s] = {
                        "l2": float(np.mean([e["l2"] for e in se])),
                        "dir": float(np.mean([e["dir_ok"] for e in se])),
                    }

            r = {
                "sample": sid, "anchor": anchor,
                "nodes": nn, "moving_at_start": nm,
                "moved": moved, "max_disp": max_disp,
                "steps": actual_steps,
                "agg_5": _agg(step_data, 5),
                "agg_10": _agg(step_data, 10),
                "per_step": per_step,
                "m3_sec": round(m3_time, 1),
                "m5_sec": round(m5_time, 1),
                "total_sec": round(offline_time + m3_time + m5_time, 1),
            }
            all_results.append(r)

            a5, a10 = r["agg_5"], r["agg_10"]
            logger.info("  Summary: @5 L2=%.4f dir=%.0f%% | @10 L2=%.4f dir=%.0f%%",
                       a5["l2"], a5["dir"] * 100, a10["l2"], a10["dir"] * 100)

        # Save intermediate
        with open(Path(args.output_dir) / f"worker{args.worker_id}_results.json", "w") as f:
            json.dump(all_results, f, indent=2, default=str)

    # ── Final report ──
    _report(all_results, anchors, args)


def _report(results, anchors, args):
    if not results:
        logger.error("No results!")
        return

    logger.info("\n" + "=" * 90)
    logger.info("FINAL REPORT — Worker %d", args.worker_id)
    logger.info("=" * 90)

    # Table
    logger.info("\n%-10s %5s %5s %5s %6s %6s %6s %6s %6s %6s",
               "Video", "Anch", "Nodes", "Mov", "L2@5", "Dir@5", "L2@10", "Dir@10", "Moved", "Secs")
    logger.info("-" * 90)
    for r in results:
        a5, a10 = r["agg_5"], r["agg_10"]
        logger.info("%-10s %5d %5d %5d %6.4f %5.0f%% %6.4f %5.0f%% %6s %5.0f",
                    r["sample"][:10], r["anchor"], r["nodes"], r["moving_at_start"],
                    a5["l2"], a5["dir"] * 100, a10["l2"], a10["dir"] * 100,
                    "Y" if r["moved"] else "N", r["m5_sec"])

    # Per-anchor agg
    logger.info("\nPer-anchor:")
    for anc in anchors:
        ar = [r for r in results if r["anchor"] == anc]
        if not ar: continue
        l5 = [r["agg_5"]["l2"] for r in ar if r["agg_5"]["l2"] >= 0]
        d5 = [r["agg_5"]["dir"] for r in ar if r["agg_5"]["dir"] >= 0]
        l10 = [r["agg_10"]["l2"] for r in ar if r["agg_10"]["l2"] >= 0]
        d10 = [r["agg_10"]["dir"] for r in ar if r["agg_10"]["dir"] >= 0]
        nm = sum(1 for r in ar if r["moved"])
        logger.info("  Anchor %d (%d videos): @5 L2=%.4f(%.0fpx) dir=%.0f%% | "
                    "@10 L2=%.4f(%.0fpx) dir=%.0f%% | moved=%d/%d",
                    anc, len(ar),
                    np.mean(l5) if l5 else -1, np.mean(l5) * IMAGE_RES if l5 else -1,
                    np.mean(d5) * 100 if d5 else -1,
                    np.mean(l10) if l10 else -1, np.mean(l10) * IMAGE_RES if l10 else -1,
                    np.mean(d10) * 100 if d10 else -1, nm, len(ar))

    # Per-step error growth
    max_s = max(r["steps"] for r in results)
    logger.info("\nPer-step error growth (all videos/anchors):")
    logger.info("  %4s %8s %10s %8s", "Step", "L2", "px@512", "Dir%")
    for s in range(1, max_s + 1):
        l2s = [r["per_step"][s]["l2"] for r in results if s in r["per_step"]]
        ds = [r["per_step"][s]["dir"] for r in results if s in r["per_step"]]
        if l2s:
            logger.info("  %4d %8.4f %9.1f %7.1f%%",
                       s, np.mean(l2s), np.mean(l2s) * IMAGE_RES, np.mean(ds) * 100)

    # Static rate
    ns = sum(1 for r in results if not r["moved"])
    logger.info("\nStatic rate: %d/%d (%.0f%%)", ns, len(results), ns / len(results) * 100)

    # Overall
    all_l5 = [r["agg_5"]["l2"] for r in results if r["agg_5"]["l2"] >= 0]
    all_d5 = [r["agg_5"]["dir"] for r in results if r["agg_5"]["dir"] >= 0]
    all_l10 = [r["agg_10"]["l2"] for r in results if r["agg_10"]["l2"] >= 0]
    all_d10 = [r["agg_10"]["dir"] for r in results if r["agg_10"]["dir"] >= 0]
    logger.info("\nOVERALL:")
    logger.info("  @5  steps: L2=%.4f (%.1fpx)  Dir=%.1f%%",
               np.mean(all_l5), np.mean(all_l5) * IMAGE_RES, np.mean(all_d5) * 100)
    logger.info("  @10 steps: L2=%.4f (%.1fpx)  Dir=%.1f%%",
               np.mean(all_l10), np.mean(all_l10) * IMAGE_RES, np.mean(all_d10) * 100)

    summary = {
        "worker_id": args.worker_id,
        "num_videos": len(set(r["sample"] for r in results)),
        "num_anchor_runs": len(results),
        "anchors": anchors,
        "overall_l2_5": float(np.mean(all_l5)) if all_l5 else -1,
        "overall_dir_5": float(np.mean(all_d5)) if all_d5 else -1,
        "overall_l2_10": float(np.mean(all_l10)) if all_l10 else -1,
        "overall_dir_10": float(np.mean(all_d10)) if all_d10 else -1,
        "static_rate": ns / len(results) if results else 0,
        "results": results,
    }
    with open(Path(args.output_dir) / f"summary_w{args.worker_id}.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Saved to %s", args.output_dir)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline_cophy.yaml")
    p.add_argument("--data_root", default="data/processed/cophy3")
    p.add_argument("--total_samples", type=int, default=10)
    p.add_argument("--num_steps", type=int, default=10)
    p.add_argument("--anchors", nargs="+", default=["30", "50", "70"])
    p.add_argument("--output_dir", default="outputs/m5v2_full")
    p.add_argument("--worker_id", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log_level", default="INFO")
    args = p.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    run(args)


if __name__ == "__main__":
    main()
