#!/usr/bin/env python3
"""
Evaluate Sokoban predictions against ground truth using the rule checker.

Can run in two modes:
  1. GT validation: verify that the GT trajectories have zero rule violations (sanity check)
  2. Prediction evaluation: compare predicted trajectory against GT + count violations

Usage:
    # GT sanity check
    python scripts/eval_sokoban_rules.py --mode gt_check \
        --data_root data/processed/sokoban --split valid

    # Evaluate predictions (future: after LLM rollout)
    python scripts/eval_sokoban_rules.py --mode eval_pred \
        --data_root data/processed/sokoban --split valid \
        --pred_dir outputs/sokoban_pred/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loaders import load_dataset
from modules.sokoban_rules import SokobanRuleChecker, TrajectoryReport

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def gt_sanity_check(data_root: str, split: str, max_samples: int = 0):
    """Verify GT trajectories have zero violations."""
    loader = load_dataset("sokoban", root=data_root, split=split)
    logger.info("Loaded %d samples for split '%s'", len(loader), split)

    total_steps = 0
    total_violations = 0
    total_deadlocks = 0
    per_rule_violations: dict = {}

    n = len(loader) if max_samples <= 0 else min(max_samples, len(loader))

    for i in range(n):
        sample = loader[i]
        sgs = sample.gt_scene_graphs
        actions = sample.metadata.get("actions", [])

        if not sgs or not actions:
            continue

        # Build checker with wall/target info from first SG
        checker = SokobanRuleChecker.from_sample_json({"scene_graphs": sgs})

        # Need to add walls - extract from the grid if we have access
        sample_dir = Path(loader.samples[i].get("sample_dir", ""))
        sample_json = sample_dir / "sample.json"
        if sample_json.exists():
            with open(sample_json, "r", encoding="utf-8") as f:
                full_data = json.load(f)
            env = full_data["scene_graphs"][0].get("environment", {})
            targets = env.get("targets", [])
            for t in targets:
                checker.targets.add((t["row"], t["col"]))

        report = checker.check_trajectory(sgs, actions)
        total_steps += len(report.steps)
        total_violations += report.total_violations
        total_deadlocks += report.total_deadlocks

        summary = report.summary()
        for rule, count in summary["violation_breakdown"].items():
            per_rule_violations[rule] = per_rule_violations.get(rule, 0) + count

        if report.total_violations > 0:
            logger.warning(
                "  %s: %d violations! %s",
                sample.video_id, report.total_violations,
                summary["violation_breakdown"],
            )

    logger.info("=" * 60)
    logger.info("GT Sanity Check Results (%s, %d samples, %d steps):", split, n, total_steps)
    logger.info("  Total violations: %d (rate: %.4f)", total_violations,
                total_violations / max(total_steps, 1))
    logger.info("  Total deadlocks:  %d (rate: %.4f)", total_deadlocks,
                total_deadlocks / max(total_steps, 1))
    if per_rule_violations:
        logger.info("  Per-rule breakdown: %s", per_rule_violations)
    else:
        logger.info("  All GT trajectories are violation-free.")
    logger.info("=" * 60)


def eval_predictions(data_root: str, split: str, pred_dir: str, max_samples: int = 0):
    """Evaluate predicted trajectories against GT."""
    loader = load_dataset("sokoban", root=data_root, split=split)
    pred_path = Path(pred_dir)

    if not pred_path.exists():
        logger.error("Prediction directory not found: %s", pred_path)
        return

    total_steps = 0
    total_violations = 0
    total_deadlocks = 0
    position_correct = 0
    position_total = 0
    per_rule: dict = {}

    n = len(loader) if max_samples <= 0 else min(max_samples, len(loader))

    for i in range(n):
        sample = loader[i]
        pred_file = pred_path / f"{sample.video_id}.json"
        if not pred_file.exists():
            continue

        with open(pred_file, "r", encoding="utf-8") as f:
            pred_data = json.load(f)

        pred_sgs = pred_data.get("predicted_scene_graphs", [])
        gt_sgs = sample.gt_scene_graphs
        actions = sample.metadata.get("actions", [])

        if not pred_sgs:
            continue

        # Build checker
        checker = SokobanRuleChecker.from_sample_json({"scene_graphs": gt_sgs})

        sample_dir = Path(loader.samples[i].get("sample_dir", ""))
        sample_json = sample_dir / "sample.json"
        if sample_json.exists():
            with open(sample_json, "r", encoding="utf-8") as f:
                full_data = json.load(f)
            for t in full_data["scene_graphs"][0].get("environment", {}).get("targets", []):
                checker.targets.add((t["row"], t["col"]))

        # Check predicted trajectory
        start_idx = sample.conditioning_frames
        pred_actions = actions[start_idx:start_idx + len(pred_sgs) - 1]

        if len(pred_sgs) > 1:
            report = checker.check_trajectory(pred_sgs, pred_actions)
            total_steps += len(report.steps)
            total_violations += report.total_violations
            total_deadlocks += report.total_deadlocks
            for rule, cnt in report.summary()["violation_breakdown"].items():
                per_rule[rule] = per_rule.get(rule, 0) + cnt

        # Position accuracy: compare pred vs GT
        n_compare = min(len(pred_sgs), len(gt_sgs) - start_idx)
        for j in range(n_compare):
            gt_sg = gt_sgs[start_idx + j]
            pred_sg = pred_sgs[j]
            gt_nodes = {n["id"]: n for n in gt_sg.get("nodes", [])}
            pred_nodes = {n["id"]: n for n in pred_sg.get("nodes", [])}

            for nid in gt_nodes:
                position_total += 1
                if nid in pred_nodes:
                    gt_pos = checker._get_pos(gt_nodes[nid])
                    pr_pos = checker._get_pos(pred_nodes[nid])
                    if gt_pos == pr_pos:
                        position_correct += 1

    logger.info("=" * 60)
    logger.info("Prediction Evaluation (%s):", split)
    logger.info("  Steps checked: %d", total_steps)
    logger.info("  Violations: %d (rate: %.4f)", total_violations,
                total_violations / max(total_steps, 1))
    logger.info("  Deadlocks:  %d (rate: %.4f)", total_deadlocks,
                total_deadlocks / max(total_steps, 1))
    logger.info("  Position accuracy: %d/%d = %.4f", position_correct, position_total,
                position_correct / max(position_total, 1))
    if per_rule:
        logger.info("  Violation breakdown: %s", per_rule)
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["gt_check", "eval_pred"], default="gt_check")
    parser.add_argument("--data_root", default="data/processed/sokoban")
    parser.add_argument("--split", default="valid")
    parser.add_argument("--pred_dir", default="outputs/sokoban_pred")
    parser.add_argument("--max_samples", type=int, default=0)
    args = parser.parse_args()

    if args.mode == "gt_check":
        gt_sanity_check(args.data_root, args.split, args.max_samples)
    else:
        eval_predictions(args.data_root, args.split, args.pred_dir, args.max_samples)


if __name__ == "__main__":
    main()
