"""
LLM Rule World Model — Main Rollout Loop

Orchestrates the full pipeline:
  Offline:  M1 (attribute estimation) → M2 (rule extraction)
  Online:   M3 (scene graph) → M4 (event detection) → M5 (LLM evolution) → M6 (frame generation)
            with periodic re-anchoring every K steps.

Usage:
    python main_rollout.py --config configs/model_config.yaml \
                           --video_dir /path/to/frames \
                           --num_steps 20 --re_anchor_k 5

    # Or load frames from a video file:
    python main_rollout.py --config configs/model_config.yaml \
                           --video_file /path/to/video.mp4 \
                           --num_steps 20
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from PIL import Image

from modules.m1_attribute_estimator import PhysicalAttributeEstimator
from modules.m2_rule_extractor import SceneRuleExtractor
from modules.m3_scene_graph_extractor import SceneGraphExtractor
from modules.m4_event_detector import ImmediateRuleDetector
from modules.m5_llm_evolver import LLMSceneGraphEvolver
from modules.m6_controlnet_generator import ControlNetFrameGenerator
from evaluation.physics_checker import PhysicsConsistencyChecker
from evaluation.visualizer import RolloutVisualizer

logger = logging.getLogger("rollout")


class PhysicsAwareRollout:
    """
    Full multi-step rollout with re-anchoring.

    Modules:
        M1: PhysicalAttributeEstimator  (VLM, offline)
        M2: SceneRuleExtractor          (VLM, offline)
        M3: SceneGraphExtractor         (VLM, online)
        M4: ImmediateRuleDetector       (rule-based, online)
        M5: LLMSceneGraphEvolver        (LLM, online)
        M6: ControlNetFrameGenerator    (diffusion, online)
    """

    def __init__(self, config: Dict[str, Any], re_anchor_k: int = 5):
        self.K = re_anchor_k

        vlm_cfg = config["vlm"]
        llm_cfg = config["llm"]
        cn_cfg = config.get("controlnet", {})

        self.attribute_estimator = PhysicalAttributeEstimator(vlm_cfg)
        self.rule_extractor = SceneRuleExtractor(vlm_cfg)
        self.scene_graph_extractor = SceneGraphExtractor(vlm_cfg)
        self.event_detector = ImmediateRuleDetector()
        self.llm_evolver = LLMSceneGraphEvolver(llm_cfg)
        self.frame_generator = ControlNetFrameGenerator(cn_cfg)

        self.physics_checker = PhysicsConsistencyChecker()
        self.visualizer = RolloutVisualizer()

    def run(
        self,
        video_frames: List[Image.Image],
        num_rollout_steps: int,
        sample_interval: int = 5,
        save_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Args:
            video_frames: Historical frames (PIL Images) for conditioning.
            num_rollout_steps: How many future frames to generate.
            sample_interval: Sub-sampling interval for M1/M2.
            save_dir: Directory to save outputs (optional).
        Returns:
            Dict with generated frames, scene graphs, reasoning logs, etc.
        """
        # ===== OFFLINE PRE-PROCESSING =====
        logger.info("=" * 60)
        logger.info("OFFLINE PRE-PROCESSING")
        logger.info("=" * 60)

        logger.info("Step 1: Estimating physical attributes (M1)...")
        attribute_db = self.attribute_estimator.estimate_attributes(
            video_frames, sample_interval=sample_interval
        )

        logger.info("Step 2: Extracting scene rules (M2)...")
        rule_db = self.rule_extractor.extract_rules(
            video_frames, attribute_db, sample_interval=sample_interval
        )

        # ===== ONLINE ROLLOUT (chunk-based) =====
        logger.info("=" * 60)
        logger.info("ONLINE ROLLOUT — %d steps, K=%d (batch SVD)", num_rollout_steps, self.K)
        logger.info("=" * 60)

        M3_CTX = 5

        generated_frames: List[Image.Image] = []
        scene_graphs: List[Dict[str, Any]] = []
        reasoning_logs: List[Dict[str, Any]] = []

        available_frames: List[Image.Image] = list(video_frames)
        anchor_frame = video_frames[-1]
        steps_done = 0

        while steps_done < num_rollout_steps:
            chunk_size = min(self.K, num_rollout_steps - steps_done)
            chunk_start_idx = len(video_frames) + steps_done

            logger.info(
                "--- Chunk: steps %d–%d (frames %d–%d) ---",
                steps_done + 1, steps_done + chunk_size,
                chunk_start_idx, chunk_start_idx + chunk_size - 1,
            )

            # M3: extract scene graph from multi-frame context
            context_frames = available_frames[-M3_CTX:]
            scene_graph_t = self.scene_graph_extractor.extract(
                context_frames, attribute_db, frame_id=chunk_start_idx - 1
            )
            if steps_done == 0:
                scene_graphs.append(scene_graph_t)

            # M4 + M5 for each step in the chunk
            for k in range(chunk_size):
                frame_idx = chunk_start_idx + k
                logger.info("  Step %d/%d (frame %d) — M4+M5",
                            steps_done + k + 1, num_rollout_steps, frame_idx)

                immediate_events = self.event_detector.detect(scene_graph_t, rule_db)
                scene_graph_next, reasoning, text_desc = self.llm_evolver.evolve(
                    scene_graph_t, rule_db, immediate_events, frame_t=frame_idx
                )

                scene_graphs.append(scene_graph_next)
                reasoning_logs.append({
                    "step": steps_done + k,
                    "frame_id": frame_idx,
                    "events": immediate_events,
                    "reasoning": reasoning,
                    "text_description": text_desc,
                })
                scene_graph_t = scene_graph_next

            # M6: generate all chunk frames in one SVD pass
            logger.info("  M6: generating %d frames from anchor...", chunk_size)
            chunk_frames = self.frame_generator.generate_frame_batch(
                conditioning_frame=anchor_frame,
                num_frames=chunk_size,
            )
            generated_frames.extend(chunk_frames)

            available_frames.extend(chunk_frames)
            anchor_frame = chunk_frames[-1]
            steps_done += chunk_size

        # Physics consistency check
        check_result = self.physics_checker.check_sequence(scene_graphs)
        logger.info("Physics check: %s", check_result["summary"])

        # Save outputs
        if save_dir:
            self._save_outputs(
                save_dir, generated_frames, scene_graphs, reasoning_logs,
                attribute_db, rule_db, check_result,
            )

        return {
            "generated_frames": generated_frames,
            "scene_graphs": scene_graphs,
            "reasoning_logs": reasoning_logs,
            "attribute_db": attribute_db,
            "rule_db": rule_db,
            "physics_check": check_result,
        }

    def _save_outputs(
        self,
        save_dir: str,
        frames: List[Image.Image],
        scene_graphs: list,
        reasoning_logs: list,
        attribute_db: dict,
        rule_db: dict,
        physics_check: dict,
    ) -> None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Save frames
        frames_dir = out / "frames"
        frames_dir.mkdir(exist_ok=True)
        for i, f in enumerate(frames):
            f.save(frames_dir / f"gen_{i:04d}.png")

        # Save structured data
        for name, data in [
            ("scene_graphs.json", scene_graphs),
            ("reasoning_logs.json", reasoning_logs),
            ("attribute_db.json", attribute_db),
            ("rule_db.json", rule_db),
            ("physics_check.json", physics_check),
        ]:
            with open(out / name, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info("All outputs saved to %s", out)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="LLM Rule World Model — Rollout")
    parser.add_argument("--config", type=str, default="configs/model_config.yaml")

    # Data source — three mutually exclusive ways to load frames
    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument(
        "--dataset", type=str, default=None,
        help="Named dataset: cophy | clevrer | physion | generic",
    )
    data_group.add_argument(
        "--video_dir", type=str, default=None,
        help="Directory of frame images (shortcut for --dataset generic)",
    )
    data_group.add_argument(
        "--video_file", type=str, default=None,
        help="Single video file (shortcut for --dataset generic)",
    )

    # Dataset options
    parser.add_argument("--data_root", type=str, default=None,
                        help="Root directory of the named dataset")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--scenario", type=str, default=None,
                        help="Sub-scenario (e.g. BallsCF for CoPhy, dominoes for Physion)")
    parser.add_argument("--sample_idx", type=int, default=0,
                        help="Which sample to run from the dataset (default: first)")

    # Rollout options
    parser.add_argument("--num_steps", type=int, default=20)
    parser.add_argument("--re_anchor_k", type=int, default=5)
    parser.add_argument("--sample_interval", type=int, default=5)
    parser.add_argument("--save_dir", type=str, default="outputs/rollout_run")
    parser.add_argument("--log_level", type=str, default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # ---- Load data via unified loader interface ----
    from data.loaders import load_dataset, VideoSample

    if args.dataset:
        loader_kwargs = {}
        if args.scenario:
            loader_kwargs["scenario"] = args.scenario
        loader = load_dataset(
            name=args.dataset,
            root=args.data_root or args.dataset,
            split=args.split,
            **loader_kwargs,
        )
        sample: VideoSample = loader[args.sample_idx]
    elif args.video_dir:
        loader = load_dataset(name="generic", root=args.video_dir, split="test")
        sample = loader[0]
    else:
        # --video_file: wrap the single file in a temp directory for generic loader
        from pathlib import Path as _P
        vp = _P(args.video_file)
        loader = load_dataset(name="generic", root=str(vp.parent), split="test")
        sample = loader[0]

    logger.info(
        "Loaded sample '%s': %d total frames, %d conditioning frames.",
        sample.video_id, len(sample.frames), sample.conditioning_frames,
    )

    # ---- Run rollout ----
    rollout = PhysicsAwareRollout(config, re_anchor_k=args.re_anchor_k)
    results = rollout.run(
        video_frames=sample.history_frames,
        num_rollout_steps=args.num_steps or sample.num_future_frames,
        sample_interval=args.sample_interval,
        save_dir=args.save_dir,
    )

    # ---- Evaluate against GT if available ----
    if sample.gt_scene_graphs and len(sample.gt_scene_graphs) > sample.conditioning_frames:
        from evaluation.metrics import compute_metrics

        gt_sgs = sample.gt_scene_graphs[sample.conditioning_frames:]
        pred_sgs = results["scene_graphs"][1:]   # skip the initial (conditioning) SG
        metrics = compute_metrics(pred_sgs, gt_sgs, results["generated_frames"], sample.future_frames)
        logger.info("Evaluation metrics: %s", json.dumps(
            {k: v for k, v in metrics.items() if not k.startswith("per_step")},
            indent=2,
        ))

    logger.info(
        "Done. Generated %d frames. Physics violations: %d.",
        len(results["generated_frames"]),
        results["physics_check"]["total_violations"],
    )


if __name__ == "__main__":
    main()
