"""
Module M6 — Parallel Frame Generation with SD + ControlNet.

Architecture (v3 — "plan-then-render"):
  1.  M5 produces a full N-step trajectory [SG_{t+1}, ..., SG_{t+N}] in ONE
      LLM call.
  2.  M6 generates N frames **independently** from the SAME clean anchor frame.
      Each frame receives its own synthetic control image (balls drawn at the
      predicted position for that specific timestep) and its own motion prompt.
  3.  Because every frame is generated from the clean anchor (not from the
      previous generated frame), there is ZERO recursive quality degradation,
      and frames can be rendered in parallel.

Fallback: SVD batch generation (legacy, no text control).
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class ControlNetFrameGenerator:
    """M6: Generate future video frames guided by evolved scene graphs."""

    def __init__(
        self,
        cfg: dict,
        vlm_backend=None,
        motion_prompt_template: str = "",
    ):
        import threading

        self.cfg = cfg
        self.mode = cfg.get("mode", "controlnet")
        self.vlm = vlm_backend
        self.motion_prompt_template = motion_prompt_template
        self._cn_pipeline = None
        self._svd_pipeline = None
        self._cn_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Lazy pipeline loading
    # ------------------------------------------------------------------

    def _load_controlnet_pipeline(self):
        if self._cn_pipeline is not None:
            return

        import torch
        from diffusers import (
            ControlNetModel,
            StableDiffusionControlNetImg2ImgPipeline,
        )

        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(
            self.cfg.get("torch_dtype", "float16"), torch.float16
        )

        cn_name = self.cfg.get(
            "controlnet_model", "lllyasviel/control_v11p_sd15_canny"
        )
        sd_name = self.cfg.get(
            "sd_model", "stable-diffusion-v1-5/stable-diffusion-v1-5"
        )

        logger.info("Loading ControlNet: %s", cn_name)
        controlnet = ControlNetModel.from_pretrained(
            cn_name, torch_dtype=torch_dtype
        )

        logger.info("Loading SD + ControlNet img2img: %s", sd_name)
        self._cn_pipeline = (
            StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                sd_name,
                controlnet=controlnet,
                torch_dtype=torch_dtype,
                safety_checker=None,
                requires_safety_checker=False,
            )
        )

        device = self.cfg.get("device", "cuda:4")
        self._cn_pipeline = self._cn_pipeline.to(device)
        self._cn_pipeline.set_progress_bar_config(disable=True)
        logger.info("SD + ControlNet pipeline ready on %s", device)

    def _load_svd_pipeline(self):
        if self._svd_pipeline is not None:
            return

        import torch
        from diffusers import StableVideoDiffusionPipeline

        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(
            self.cfg.get("torch_dtype", "float16"), torch.float16
        )

        model_name = self.cfg.get(
            "svd_model",
            self.cfg.get(
                "model_name", "stabilityai/stable-video-diffusion-img2vid-xt"
            ),
        )
        logger.info("Loading SVD pipeline: %s", model_name)
        self._svd_pipeline = StableVideoDiffusionPipeline.from_pretrained(
            model_name, torch_dtype=torch_dtype
        )
        device = self.cfg.get("device", "cuda:4")
        self._svd_pipeline = self._svd_pipeline.to(device)

    # ------------------------------------------------------------------
    # Position mapping: qualitative scene-graph labels → normalised [0,1]
    # ------------------------------------------------------------------

    _X_MAP: Dict[str, float] = {
        "far_left": 0.08, "left-": 0.15, "left": 0.22,
        "center_left": 0.33, "center-left": 0.33, "center-": 0.38,
        "center": 0.50,
        "center+": 0.62, "center_right": 0.67, "center-right": 0.67,
        "right-": 0.72, "right": 0.78, "right+": 0.85, "far_right": 0.92,
    }
    _Y_MAP: Dict[str, float] = {
        "far_top": 0.08, "top-": 0.15, "top": 0.22,
        "middle-": 0.38, "middle": 0.50, "middle+": 0.62,
        "bottom-": 0.72, "bottom": 0.78, "bottom+": 0.85, "far_bottom": 0.92,
    }

    # ------------------------------------------------------------------
    # Ball detection (colour-based, for CoPhy-style scenes)
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_balls(img_np: np.ndarray) -> List[Dict[str, Any]]:
        """Detect coloured balls via HSV thresholding."""
        import cv2

        hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
        specs = [
            ("red",   [(0, 70, 70, 10, 255, 255), (170, 70, 70, 180, 255, 255)]),
            ("green", [(35, 70, 70, 85, 255, 255)]),
            ("blue",  [(100, 70, 70, 130, 255, 255)]),
        ]
        balls: List[Dict[str, Any]] = []
        for color, ranges in specs:
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo_h, lo_s, lo_v, hi_h, hi_s, hi_v in ranges:
                mask |= cv2.inRange(hsv, (lo_h, lo_s, lo_v), (hi_h, hi_s, hi_v))
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if contours:
                c = max(contours, key=cv2.contourArea)
                (cx, cy), radius = cv2.minEnclosingCircle(c)
                if radius > 3:
                    balls.append({
                        "color": color,
                        "cx": int(cx), "cy": int(cy), "r": max(int(radius), 5),
                    })
        return balls

    # ------------------------------------------------------------------
    # Synthetic canny control image — balls at PREDICTED positions
    # ------------------------------------------------------------------

    def _build_synthetic_control(
        self,
        anchor_padded: np.ndarray,
        evolved_sg: Dict[str, Any],
        target_w: int,
        target_h: int,
        canny_low: int = 80,
        canny_high: int = 180,
    ) -> Image.Image:
        """Build a ControlNet canny map with balls drawn at predicted positions.

        1. Extract canny edges from anchor → background structure.
        2. Detect balls in anchor → mask out their old edges.
        3. Map evolved SG positions → pixel coords.
        4. Draw white circles at NEW positions.
        """
        import cv2

        gray = cv2.cvtColor(anchor_padded, cv2.COLOR_RGB2GRAY)
        canny = cv2.Canny(gray, canny_low, canny_high)

        detected = self._detect_balls(anchor_padded)
        avg_radius = 30
        if detected:
            avg_radius = max(int(np.mean([b["r"] for b in detected])), 10)
            for b in detected:
                cv2.circle(canny, (b["cx"], b["cy"]), b["r"] + 8, 0, -1)

        for node in evolved_sg.get("nodes", []):
            pos = node.get("position", {})
            nx = self._X_MAP.get(str(pos.get("x", "center")), 0.5)
            ny = self._Y_MAP.get(str(pos.get("y", "middle")), 0.5)
            new_cx = int(nx * target_w)
            new_cy = int(ny * target_h)
            cv2.circle(canny, (new_cx, new_cy), avg_radius, 255, 2)

        return Image.fromarray(np.stack([canny] * 3, axis=-1))

    def build_precise_control(
        self,
        anchor_padded: np.ndarray,
        evolved_sg: Dict[str, Any],
        target_w: int,
        target_h: int,
        canny_low: int = 80,
        canny_high: int = 180,
    ) -> Image.Image:
        """Build canny map using precise position_norm coordinates.

        Unlike ``_build_synthetic_control`` (which maps qualitative labels
        like "center"/"top"), this reads ``position_norm.x/y`` directly
        as [0,1] floats, giving pixel-level placement accuracy.
        """
        import cv2

        gray = cv2.cvtColor(anchor_padded, cv2.COLOR_RGB2GRAY)
        canny = cv2.Canny(gray, canny_low, canny_high)

        detected = self._detect_balls(anchor_padded)
        avg_radius = 30
        if detected:
            avg_radius = max(int(np.mean([b["r"] for b in detected])), 10)
            for b in detected:
                cv2.circle(canny, (b["cx"], b["cy"]), b["r"] + 8, 0, -1)

        for node in evolved_sg.get("nodes", []):
            pn = node.get("position_norm", {})
            nx = self._safe_float(pn.get("x"), None)
            ny = self._safe_float(pn.get("y"), None)

            if nx is None or ny is None:
                pos = node.get("position", {})
                nx = self._X_MAP.get(str(pos.get("x", "center")), 0.5)
                ny = self._Y_MAP.get(str(pos.get("y", "middle")), 0.5)

            px = int(max(0, min(1, nx)) * target_w)
            py = int(max(0, min(1, ny)) * target_h)
            cv2.circle(canny, (px, py), avg_radius, 255, 2)
            logger.debug(
                "  precise canny: %s at pixel (%d, %d) from norm (%.3f, %.3f)",
                node.get("id", "?"), px, py, nx, ny,
            )

        return Image.fromarray(np.stack([canny] * 3, axis=-1))

    @staticmethod
    def _safe_float(v, default=None):
        if v is None:
            return default
        try:
            return float(v)
        except (ValueError, TypeError):
            return default

    # ------------------------------------------------------------------
    # Aspect-ratio-safe resizing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _pad_to_target(
        img: Image.Image, target_w: int, target_h: int
    ) -> Image.Image:
        src_w, src_h = img.size
        scale = min(target_w / src_w, target_h / src_h)
        new_w, new_h = round(src_w * scale), round(src_h * scale)
        scaled = img.resize((new_w, new_h), Image.LANCZOS)
        canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
        canvas.paste(scaled, ((target_w - new_w) // 2, (target_h - new_h) // 2))
        return canvas

    @staticmethod
    def _crop_from_padded(
        frame: Image.Image,
        orig_w: int,
        orig_h: int,
        target_w: int,
        target_h: int,
    ) -> Image.Image:
        scale = min(target_w / orig_w, target_h / orig_h)
        cw, ch = round(orig_w * scale), round(orig_h * scale)
        left, top = (target_w - cw) // 2, (target_h - ch) // 2
        cropped = frame.crop((left, top, left + cw, top + ch))
        return cropped.resize((orig_w, orig_h), Image.LANCZOS)

    # ------------------------------------------------------------------
    # CLIP token limit
    # ------------------------------------------------------------------

    CLIP_SAFE_WORD_LIMIT = 55

    @classmethod
    def _clip_truncate(cls, prompt: str) -> str:
        words = prompt.split()
        if len(words) <= cls.CLIP_SAFE_WORD_LIMIT:
            return prompt
        truncated = " ".join(words[: cls.CLIP_SAFE_WORD_LIMIT])
        logger.warning(
            "    M6: Prompt truncated %d→%d words for CLIP limit.",
            len(words), cls.CLIP_SAFE_WORD_LIMIT,
        )
        return truncated

    # ------------------------------------------------------------------
    # VLM motion prompt generation
    # ------------------------------------------------------------------

    def generate_motion_prompt(
        self,
        current_frame: Image.Image,
        evolved_scene_graph: Dict[str, Any],
        m5_text_description: str = "",
    ) -> str:
        if self.vlm is None or not self.motion_prompt_template:
            return self._clip_truncate(
                self._fallback_prompt(evolved_scene_graph)
            )

        sg_compact = self._compact_scene_graph(evolved_scene_graph)
        prompt_text = (
            self.motion_prompt_template
            .replace("{scene_graph}", sg_compact)
            .replace("{m5_description}", m5_text_description or "N/A")
        )

        try:
            response = self.vlm.generate(
                text_prompt=prompt_text,
                images=[current_frame],
                max_new_tokens=80,
                temperature=0.2,
            )
            motion_prompt = response.strip().strip('"').strip("'")
            motion_prompt = self._clip_truncate(motion_prompt)
            logger.info("    M6-VLM prompt (%d words): %s",
                        len(motion_prompt.split()), motion_prompt)
            return motion_prompt
        except Exception as e:
            logger.warning(
                "    M6-VLM prompt generation failed (%s); using fallback", e
            )
            return self._clip_truncate(
                self._fallback_prompt(evolved_scene_graph)
            )

    @staticmethod
    def _compact_scene_graph(sg: Dict[str, Any]) -> str:
        parts = []
        for n in sg.get("nodes", []):
            pos = n.get("position", {})
            px, py = pos.get("x", "center"), pos.get("y", "middle")
            vel = n.get("velocity_direction", "stationary")
            state = n.get("state", "stationary")
            nid = n.get("id", "obj")
            parts.append(f"{nid}: pos=({py},{px}), vel={vel}, state={state}")
        return "; ".join(parts)

    @staticmethod
    def _fallback_prompt(sg: Dict[str, Any]) -> str:
        ball_parts = []
        for node in sg.get("nodes", []):
            pos = node.get("position", {})
            px, py = pos.get("x", "center"), pos.get("y", "middle")
            vel = node.get("velocity_direction", "stationary")
            color = node.get("id", "obj").replace("ball_", "").replace("_", " ")
            desc = f"{color} ball at {py}-{px}"
            if vel and vel != "stationary":
                desc += f" moving {vel}"
            ball_parts.append(desc)
        surface = sg.get("environment", {}).get("surface", "flat surface")
        short_surface = "checkerboard" if "checker" in surface.lower() else "flat surface"
        return ", ".join(ball_parts) + f", on {short_surface}"

    # ==================================================================
    # PRIMARY API — generate N frames independently from the SAME anchor
    # ==================================================================

    def generate_trajectory_frames(
        self,
        anchor_frame: Image.Image,
        trajectory: List[Dict[str, Any]],
        text_descriptions: Optional[List[str]] = None,
        save_debug_dir: Optional[str] = None,
    ) -> List[Image.Image]:
        """Generate N frames independently from the same anchor.

        Args:
            anchor_frame: The clean reference frame (last real history frame).
            trajectory: List of N evolved scene graphs [SG_{t+1}, ..., SG_{t+N}].
            text_descriptions: Optional per-step text descriptions from M5.
            save_debug_dir: If set, save synthetic control images for debugging.

        Returns:
            List of N generated frames.
        """
        if self.mode == "svd":
            return self._svd_batch_generate(anchor_frame, len(trajectory))

        self._load_controlnet_pipeline()

        target_h = self.cfg.get("height", 512)
        target_w = self.cfg.get("width", 512)
        orig_w, orig_h = anchor_frame.size
        input_img = self._pad_to_target(anchor_frame, target_w, target_h)
        anchor_np = np.array(input_img)

        canny_low = self.cfg.get("canny_low", 80)
        canny_high = self.cfg.get("canny_high", 180)
        strength = self.cfg.get("img2img_strength", 0.75)
        cn_scale = self.cfg.get("controlnet_conditioning_scale", 0.6)
        gs = self.cfg.get("guidance_scale", 7.5)
        steps = self.cfg.get("num_inference_steps", 30)
        neg = self.cfg.get(
            "negative_prompt",
            "blurry, low quality, distorted, artifacts, watermark, text",
        )

        n = len(trajectory)
        if text_descriptions is None:
            text_descriptions = [""] * n

        results: List[Optional[Image.Image]] = [None] * n

        for i, sg in enumerate(trajectory):
            text_desc = text_descriptions[i] if i < len(text_descriptions) else ""

            has_norm = any(
                n.get("position_norm", {}).get("x") is not None
                for n in sg.get("nodes", [])
            )
            if has_norm:
                control_image = self.build_precise_control(
                    anchor_np, sg, target_w, target_h, canny_low, canny_high,
                )
            else:
                control_image = self._build_synthetic_control(
                    anchor_np, sg, target_w, target_h, canny_low, canny_high,
                )

            if save_debug_dir:
                import os
                os.makedirs(save_debug_dir, exist_ok=True)
                control_image.save(
                    os.path.join(save_debug_dir, f"control_{i:04d}.png")
                )

            motion_prompt = self.generate_motion_prompt(
                anchor_frame, sg, text_desc,
            )

            logger.info(
                "    M6: generating frame %d/%d (step→frame %s)",
                i + 1, n, sg.get("frame_id", "?"),
            )

            with self._cn_lock:
                result = self._cn_pipeline(
                    prompt=motion_prompt,
                    negative_prompt=neg,
                    image=input_img,
                    control_image=control_image,
                    strength=strength,
                    controlnet_conditioning_scale=cn_scale,
                    guidance_scale=gs,
                    num_inference_steps=steps,
                )

            generated = result.images[0]
            output_frame = self._crop_from_padded(
                generated, orig_w, orig_h, target_w, target_h,
            )
            results[i] = output_frame

            logger.info(
                "    M6: frame %d/%d done (cn=%.2f, str=%.2f, gs=%.1f)",
                i + 1, n, cn_scale, strength, gs,
            )

        return [f for f in results if f is not None]

    # ------------------------------------------------------------------
    # Single-frame API (convenience wrapper)
    # ------------------------------------------------------------------

    def generate_next_frame(
        self,
        current_frame: Image.Image,
        evolved_scene_graph: Dict[str, Any],
        motion_prompt: Optional[str] = None,
        m5_text_description: str = "",
        anchor_frame: Optional[Image.Image] = None,
    ) -> Image.Image:
        """Generate one frame. Delegates to generate_trajectory_frames."""
        anchor = anchor_frame if anchor_frame is not None else current_frame
        frames = self.generate_trajectory_frames(
            anchor_frame=anchor,
            trajectory=[evolved_scene_graph],
            text_descriptions=[m5_text_description],
        )
        return frames[0] if frames else current_frame

    # ------------------------------------------------------------------
    # SVD batch API (legacy fallback)
    # ------------------------------------------------------------------

    def _svd_batch_generate(
        self, conditioning_frame: Image.Image, num_frames: int
    ) -> List[Image.Image]:
        self._load_svd_pipeline()

        gs = self.cfg.get(
            "svd_guidance_scale", self.cfg.get("guidance_scale", 7.5)
        )
        steps = self.cfg.get(
            "svd_num_inference_steps", self.cfg.get("num_inference_steps", 25)
        )
        target_h = self.cfg.get("svd_height", 576)
        target_w = self.cfg.get("svd_width", 1024)
        orig_w, orig_h = conditioning_frame.size

        input_img = self._pad_to_target(conditioning_frame, target_w, target_h)
        result = self._svd_pipeline(
            image=input_img,
            height=target_h,
            width=target_w,
            num_frames=num_frames + 1,
            num_inference_steps=steps,
            min_guidance_scale=gs,
            max_guidance_scale=gs,
        )
        out_frames = result.frames[0][1:]

        logger.info(
            "M6-SVD: Generated %d frames (gs=%.1f, steps=%d).",
            len(out_frames), gs, steps,
        )
        return [
            self._crop_from_padded(f, orig_w, orig_h, target_w, target_h)
            for f in out_frames
        ]

    def generate_frame_batch(
        self,
        conditioning_frame: Image.Image,
        num_frames: int,
        guidance_scale: Optional[float] = None,
    ) -> List[Image.Image]:
        """Legacy SVD API."""
        return self._svd_batch_generate(conditioning_frame, num_frames)
