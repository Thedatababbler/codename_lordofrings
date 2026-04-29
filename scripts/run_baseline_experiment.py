#!/usr/bin/env python3
"""
Baseline experiment runner for CoPhy dataset.

Key design:
  - VLM backend is created ONCE and shared across M1, M2, M3 to avoid
    loading 3 copies of the same model.
  - GPU assignment is explicit via config (device_map per model).
  - Runs N samples, collects per-sample and aggregate metrics.

Usage:
    python scripts/run_baseline_experiment.py --config configs/baseline_cophy.yaml
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from PIL import Image

from modules.model_backends import (
    VLMBackend,
    LLMBackend,
    create_vlm_backend,
    create_llm_backend,
    extract_json,
)
from modules.m1_attribute_estimator import PhysicalAttributeEstimator
from modules.m2_rule_extractor import SceneRuleExtractor
from modules.m3_scene_graph_extractor import SceneGraphExtractor
from modules.m4_event_detector import ImmediateRuleDetector
from modules.m5_llm_evolver import LLMSceneGraphEvolver
from modules.m6_controlnet_generator import ControlNetFrameGenerator
from evaluation.physics_checker import PhysicsConsistencyChecker
from evaluation.metrics import compute_metrics
from data.loaders import load_dataset, VideoSample

logger = logging.getLogger("baseline")


class SharedBackendRollout:
    """
    Physics-aware rollout that shares model backends across modules.
    VLM is loaded once and injected into M1/M2/M3.
    """

    def __init__(self, config: Dict[str, Any], re_anchor_k: int = 5):
        self.K = re_anchor_k

        logger.info("=" * 60)
        logger.info("Initializing model backends...")
        logger.info("=" * 60)

        vlm_cfg = config["vlm"]
        llm_cfg = config["llm"]

        # Shared VLM backend (M1 + M2 + M3)
        logger.info("[1/3] Loading VLM: %s", vlm_cfg["local"]["model_name"])
        shared_vlm: VLMBackend = create_vlm_backend(vlm_cfg)

        # LLM backend (M5)
        logger.info("[2/3] Loading LLM: %s", llm_cfg["local"]["model_name"])
        shared_llm: LLMBackend = create_llm_backend(llm_cfg)

        # Modules — inject shared backends to avoid loading 3 VLM copies
        prompts_dir = _PROJECT_ROOT / "prompts"

        self.attribute_estimator = PhysicalAttributeEstimator.__new__(PhysicalAttributeEstimator)
        self.attribute_estimator.vlm = shared_vlm
        self.attribute_estimator.prompt_template = (
            (prompts_dir / "attribute_estimation.txt").read_text(encoding="utf-8")
        )

        self.rule_extractor = SceneRuleExtractor.__new__(SceneRuleExtractor)
        self.rule_extractor.vlm = shared_vlm
        self.rule_extractor.prompt_template = (
            (prompts_dir / "scene_rule_extraction.txt").read_text(encoding="utf-8")
        )

        self.scene_graph_extractor = SceneGraphExtractor.__new__(SceneGraphExtractor)
        self.scene_graph_extractor.vlm = shared_vlm
        self.scene_graph_extractor.prompt_template = (
            (prompts_dir / "scene_graph_extraction.txt").read_text(encoding="utf-8")
        )

        self.event_detector = ImmediateRuleDetector()

        self.llm_evolver = LLMSceneGraphEvolver.__new__(LLMSceneGraphEvolver)
        self.llm_evolver.llm = shared_llm
        self.llm_evolver.prompt_template = (
            (prompts_dir / "llm_evolution.txt").read_text(encoding="utf-8")
        )
        multi_step_path = prompts_dir / "llm_multi_step_evolution.txt"
        self.llm_evolver.multi_step_prompt_template = (
            multi_step_path.read_text(encoding="utf-8")
            if multi_step_path.exists() else ""
        )

        # Frame generator (SD+ControlNet or SVD fallback, lazy loaded)
        motion_prompt_template = ""
        motion_prompt_path = prompts_dir / "motion_description.txt"
        if motion_prompt_path.exists():
            motion_prompt_template = motion_prompt_path.read_text(encoding="utf-8")

        fg_cfg = config.get("frame_generator", config.get("controlnet", {}))
        logger.info(
            "[3/3] Frame generator (mode=%s) will be lazy-loaded on first use.",
            fg_cfg.get("mode", "controlnet"),
        )
        self.frame_generator = ControlNetFrameGenerator(
            cfg=fg_cfg,
            vlm_backend=shared_vlm,
            motion_prompt_template=motion_prompt_template,
        )

        self.physics_checker = PhysicsConsistencyChecker()
        logger.info("All backends ready.\n")

    M3_CONTEXT_FRAMES = 5

    def run_sample(
        self,
        sample: VideoSample,
        num_rollout_steps: int,
        sample_interval: int = 5,
        save_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the full pipeline on one VideoSample.

        Architecture: "plan-then-render"
          For each K-step chunk:
            1. M3  — extract scene graph from VLM (re-anchor).
            2. M4  — detect events.
            3. M5  — multi-step evolve: predict trajectory [SG_{t+1},...,SG_{t+K}]
                     in ONE LLM call.
            4. M6  — generate K frames **independently** from the same clean
                     anchor.  Each frame gets its own synthetic control image
                     with balls at the predicted position for that timestep.
                     No recursive degradation.
        """

        history = sample.history_frames
        logger.info(
            "Processing %s — %d history frames, %d rollout steps (K=%d)",
            sample.video_id, len(history), num_rollout_steps, self.K,
        )
        t0 = time.time()

        # ===== OFFLINE: M1 (attributes) + M2 (rules) =====
        logger.info("  [Offline] M1: estimating attributes...")
        attribute_db = self.attribute_estimator.estimate_attributes(
            history, sample_interval=sample_interval
        )

        logger.info("  [Offline] M2: extracting rules...")
        rule_db = self.rule_extractor.extract_rules(
            history, attribute_db, sample_interval=sample_interval
        )

        # ===== ONLINE: plan-then-render rollout =====
        generated_frames: List[Image.Image] = []
        scene_graphs: List[Dict[str, Any]] = []
        reasoning_logs: List[Dict[str, Any]] = []

        available_frames: List[Image.Image] = list(history)
        clean_anchor: Image.Image = history[-1]

        steps_done = 0
        sg_t: Optional[Dict[str, Any]] = None

        while steps_done < num_rollout_steps:
            chunk_size = min(self.K, num_rollout_steps - steps_done)
            chunk_start_frame_idx = len(history) + steps_done

            logger.info(
                "  [Chunk] steps %d–%d (frames %d–%d)",
                steps_done + 1,
                steps_done + chunk_size,
                chunk_start_frame_idx,
                chunk_start_frame_idx + chunk_size - 1,
            )

            # --- M3: re-anchor scene graph every K steps ---
            ctx_count = self.M3_CONTEXT_FRAMES
            context_frames = available_frames[-ctx_count:]
            logger.info(
                "    M3: extracting scene graph from %d context frames...",
                len(context_frames),
            )
            sg_t = self.scene_graph_extractor.extract(
                context_frames, attribute_db,
                frame_id=chunk_start_frame_idx - 1,
            )
            if steps_done == 0:
                scene_graphs.append(sg_t)

            # --- M4: detect events ---
            events = self.event_detector.detect(sg_t, rule_db)

            # --- M5: plan full trajectory for this chunk ---
            logger.info(
                "    M5: multi-step evolve (%d steps from frame %d)...",
                chunk_size, chunk_start_frame_idx - 1,
            )
            trajectory, chunk_reasoning = self.llm_evolver.multi_step_evolve(
                sg_t, rule_db, events,
                frame_t=chunk_start_frame_idx - 1,
                num_steps=chunk_size,
            )

            text_descriptions = [
                sg.get("text_description", "") for sg in trajectory
            ]

            scene_graphs.extend(trajectory)
            reasoning_logs.append({
                "chunk_start_step": steps_done,
                "chunk_size": chunk_size,
                "events": events,
                "reasoning": chunk_reasoning,
                "trajectory_frame_ids": [
                    sg.get("frame_id", "?") for sg in trajectory
                ],
            })

            # --- M6: generate ALL chunk frames independently ---
            logger.info(
                "    M6: generating %d frames independently from clean anchor...",
                chunk_size,
            )
            debug_dir = None
            if save_dir:
                debug_dir = str(
                    Path(save_dir) / sample.video_id / "control_images"
                )
            chunk_frames = self.frame_generator.generate_trajectory_frames(
                anchor_frame=clean_anchor,
                trajectory=trajectory,
                text_descriptions=text_descriptions,
                save_debug_dir=debug_dir,
            )

            generated_frames.extend(chunk_frames)
            available_frames.extend(chunk_frames)

            if trajectory:
                sg_t = trajectory[-1]

            steps_done += chunk_size

        # Physics check
        physics_result = self.physics_checker.check_sequence(scene_graphs)
        elapsed = time.time() - t0

        # Evaluate against GT
        metrics = {}
        if sample.gt_scene_graphs and len(sample.gt_scene_graphs) > sample.conditioning_frames:
            gt_sgs = sample.gt_scene_graphs[sample.conditioning_frames:]
            pred_sgs = scene_graphs[1:]
            n_eval = min(len(pred_sgs), len(gt_sgs))
            if n_eval > 0:
                metrics = compute_metrics(
                    pred_sgs[:n_eval], gt_sgs[:n_eval],
                    generated_frames[:n_eval] if generated_frames else None,
                    sample.future_frames[:n_eval] if sample.future_frames else None,
                )

        result = {
            "video_id": sample.video_id,
            "num_generated": len(generated_frames),
            "physics_violations": physics_result["total_violations"],
            "elapsed_sec": round(elapsed, 1),
            "metrics": metrics,
            "physics_check": physics_result,
        }

        # Save per-sample outputs
        if save_dir:
            self._save_sample_outputs(
                save_dir, sample.video_id, generated_frames,
                scene_graphs, reasoning_logs, attribute_db, rule_db,
                physics_result, metrics,
            )

        return result

    @staticmethod
    def _save_sample_outputs(
        save_dir: str, video_id: str, frames: list, sgs: list,
        logs: list, attrs: dict, rules: dict, phys: dict, metrics: dict,
    ) -> None:
        out = Path(save_dir) / video_id
        out.mkdir(parents=True, exist_ok=True)

        fdir = out / "generated_frames"
        fdir.mkdir(exist_ok=True)
        for i, f in enumerate(frames):
            f.save(fdir / f"gen_{i:04d}.png")

        for name, data in [
            ("scene_graphs.json", sgs),
            ("reasoning_logs.json", logs),
            ("attribute_db.json", attrs),
            ("rule_db.json", rules),
            ("physics_check.json", phys),
            ("metrics.json", metrics),
        ]:
            with open(out / name, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def aggregate_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-sample results into summary statistics."""
    n = len(results)
    if n == 0:
        return {}

    total_violations = sum(r["physics_violations"] for r in results)
    total_time = sum(r["elapsed_sec"] for r in results)

    metric_keys = [
        "momentum_violation_rate",
        "position_accuracy",
        "collision_direction_accuracy",
        "phys_score",
        "fid",
        "ssim",
        "psnr",
        "lpips",
    ]

    aggregated_metrics = {}
    for key in metric_keys:
        vals = [
            r["metrics"].get(key) for r in results
            if r["metrics"].get(key) is not None and r["metrics"].get(key) != -1.0
        ]
        if vals:
            aggregated_metrics[f"{key}_mean"] = float(np.mean(vals))
            aggregated_metrics[f"{key}_std"] = float(np.std(vals))

    return {
        "num_samples": n,
        "total_physics_violations": total_violations,
        "avg_physics_violations": total_violations / n,
        "total_time_sec": round(total_time, 1),
        "avg_time_per_sample_sec": round(total_time / n, 1),
        "metrics": aggregated_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="Baseline experiment on CoPhy")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Override config num_samples")
    parser.add_argument("--num_steps", type=int, default=None,
                        help="Override config num_rollout_steps")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Override config output_dir")
    parser.add_argument("--log_level", type=str, default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    exp = config["experiment"]
    num_samples = args.num_samples or exp.get("num_samples", 50)
    num_steps = args.num_steps or exp.get("num_rollout_steps", 10)
    output_dir = args.output_dir or exp.get("output_dir", "outputs/baseline_cophy")
    re_anchor_k = exp.get("re_anchor_k", 5)
    sample_interval = exp.get("sample_interval", 5)
    seed = exp.get("seed", 42)

    random.seed(seed)
    np.random.seed(seed)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Save experiment config
    with open(Path(output_dir) / "config.yaml", "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    # Load dataset
    logger.info("Loading CoPhy dataset from %s ...", exp["data_root"])
    loader = load_dataset(
        name=exp["dataset"],
        root=exp["data_root"],
        split=exp.get("split", "test"),
        scenario=exp.get("scenario", "ballsCF"),
    )
    total_available = len(loader)
    num_samples = min(num_samples, total_available)
    logger.info("Dataset: %d samples available, running %d", total_available, num_samples)

    # Select samples (deterministic)
    indices = list(range(total_available))
    random.shuffle(indices)
    selected = sorted(indices[:num_samples])

    # Initialize pipeline
    rollout = SharedBackendRollout(config, re_anchor_k=re_anchor_k)

    # Run experiment
    logger.info("=" * 60)
    logger.info("Starting baseline experiment: %d samples, %d steps/sample, K=%d",
                num_samples, num_steps, re_anchor_k)
    logger.info("=" * 60)

    all_results = []
    for i, idx in enumerate(selected):
        logger.info("\n[%d/%d] Loading sample index %d ...", i + 1, num_samples, idx)
        try:
            sample = loader[idx]
            actual_steps = min(num_steps, sample.num_future_frames)
            if actual_steps <= 0:
                logger.warning("  Skipping %s: no future frames to predict.", sample.video_id)
                continue

            result = rollout.run_sample(
                sample,
                num_rollout_steps=actual_steps,
                sample_interval=sample_interval,
                save_dir=output_dir,
            )
            all_results.append(result)

            m = result["metrics"]
            logger.info(
                "  [Result] %s — violations=%d, phys_score=%.3f, "
                "momentum_vr=%.3f, pos_acc=%.3f, time=%.1fs",
                result["video_id"],
                result["physics_violations"],
                m.get("phys_score", -1),
                m.get("momentum_violation_rate", -1),
                m.get("position_accuracy", -1),
                result["elapsed_sec"],
            )
        except Exception as e:
            logger.error("  [ERROR] Sample %d failed: %s", idx, e, exc_info=True)
            continue

        # Save intermediate results every 10 samples
        if (i + 1) % 10 == 0:
            _save_results(output_dir, all_results)

    # Final aggregation
    summary = aggregate_results(all_results)
    _save_results(output_dir, all_results, summary)

    logger.info("\n" + "=" * 60)
    logger.info("EXPERIMENT COMPLETE")
    logger.info("=" * 60)
    logger.info("Samples processed: %d/%d", len(all_results), num_samples)
    if summary.get("metrics"):
        for k, v in summary["metrics"].items():
            logger.info("  %s: %.4f", k, v)
    logger.info("Total time: %.1f s (avg %.1f s/sample)",
                summary.get("total_time_sec", 0),
                summary.get("avg_time_per_sample_sec", 0))
    logger.info("Results saved to: %s", output_dir)


def _save_results(
    output_dir: str,
    results: List[Dict[str, Any]],
    summary: Optional[Dict[str, Any]] = None,
) -> None:
    out = Path(output_dir)
    with open(out / "per_sample_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    if summary:
        with open(out / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)


if __name__ == "__main__":
    main()
