"""
Visualization utilities for rollout results.

Provides:
  - Side-by-side frame comparison (generated vs ground truth)
  - SceneGraph rendering as text / simple diagram
  - Metric curves over rollout steps
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class RolloutVisualizer:
    """Visualize rollout outputs: frames, scene graphs, and metric curves."""

    def __init__(self, output_dir: str = "outputs/visualizations"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_frame_comparison(
        self,
        generated_frames: List[Any],
        gt_frames: Optional[List[Any]] = None,
        filename_prefix: str = "comparison",
    ) -> Path:
        """
        Create a side-by-side comparison grid of generated and GT frames.
        Returns the path to the saved image.
        """
        from PIL import Image

        n = len(generated_frames)
        if gt_frames:
            n = min(n, len(gt_frames))

        sample_w, sample_h = generated_frames[0].size
        cols = min(n, 10)
        rows = 2 if gt_frames else 1

        grid = Image.new("RGB", (cols * sample_w, rows * sample_h), color=(255, 255, 255))

        for i in range(cols):
            grid.paste(generated_frames[i], (i * sample_w, 0))
            if gt_frames and i < len(gt_frames):
                grid.paste(gt_frames[i], (i * sample_w, sample_h))

        out_path = self.output_dir / f"{filename_prefix}.png"
        grid.save(out_path)
        logger.info("Saved frame comparison to %s", out_path)
        return out_path

    def save_scene_graph_sequence(
        self,
        scene_graphs: List[Dict[str, Any]],
        filename: str = "scene_graphs.json",
    ) -> Path:
        """Dump the full scene graph sequence to JSON for inspection."""
        out_path = self.output_dir / filename
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(scene_graphs, f, ensure_ascii=False, indent=2)
        logger.info("Saved %d scene graphs to %s", len(scene_graphs), out_path)
        return out_path

    def plot_metrics(
        self,
        metrics: Dict[str, Any],
        filename: str = "metrics_curve.png",
    ) -> Path:
        """Plot per-step metric curves and save to file."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not installed; skipping metric plots.")
            out_path = self.output_dir / filename.replace(".png", ".json")
            with open(out_path, "w") as f:
                json.dump(metrics, f, indent=2)
            return out_path

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        steps = list(range(1, metrics.get("num_steps_evaluated", 0) + 1))

        mvr = metrics.get("per_step_momentum_violation", [])
        if mvr:
            axes[0].plot(steps[: len(mvr)], mvr, "r-o", markersize=3)
            axes[0].set_title("Momentum Violation Rate")
            axes[0].set_xlabel("Step")
            axes[0].set_ylabel("Violation Rate")
            axes[0].set_ylim(-0.05, 1.05)

        pos = metrics.get("per_step_position_accuracy", [])
        if pos:
            axes[1].plot(steps[: len(pos)], pos, "b-o", markersize=3)
            axes[1].set_title("Position Accuracy")
            axes[1].set_xlabel("Step")
            axes[1].set_ylabel("Accuracy")
            axes[1].set_ylim(-0.05, 1.05)

        col = metrics.get("per_step_collision_accuracy", [])
        if col:
            axes[2].plot(steps[: len(col)], col, "g-o", markersize=3)
            axes[2].set_title("Collision Direction Accuracy")
            axes[2].set_xlabel("Step")
            axes[2].set_ylabel("Accuracy")
            axes[2].set_ylim(-0.05, 1.05)

        plt.tight_layout()
        out_path = self.output_dir / filename
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        logger.info("Saved metric plots to %s", out_path)
        return out_path

    def scene_graph_to_text(self, sg: Dict[str, Any]) -> str:
        """Render a SceneGraph as readable text."""
        lines = [f"=== Frame {sg.get('frame_id', '?')} ==="]
        for node in sg.get("nodes", []):
            pos = node.get("position", {})
            lines.append(
                f"  [{node['id']}] {node.get('class', '?')} "
                f"@ ({pos.get('x', '?')}, {pos.get('y', '?')}) "
                f"vel={node.get('velocity_magnitude', '?')} {node.get('velocity_direction', '')} "
                f"state={node.get('state', '?')}"
            )
        for edge in sg.get("edges", []):
            lines.append(
                f"  {edge['from']} --[{edge.get('relation', '?')}]--> {edge['to']} "
                f"(dist={edge.get('distance', '?')})"
            )
        env = sg.get("environment", {})
        if env:
            lines.append(f"  ENV: surface={env.get('surface')}, friction={env.get('friction_level')}")
        return "\n".join(lines)
