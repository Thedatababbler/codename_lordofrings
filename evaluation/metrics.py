"""
Evaluation metrics for the LLM Rule World Model.

Metrics:
  - Momentum violation rate  (qualitative velocity comparison)
  - Qualitative position accuracy  (discretised spatial-bin comparison)
  - Collision direction accuracy  (velocity after close-approach events)
  - Image quality: SSIM, PSNR, LPIPS
  - FID (Fréchet Inception Distance)
  - PhysScore (composite physics consistency score)

Design notes:
  * Predicted scene-graphs use VLM-assigned IDs like ``ball_red``, while
    ground-truth graphs use ``obj_0`` with a ``color`` field.  We build a
    fuzzy colour-based mapping so the two can be compared.
  * GT position is a numeric string (``"2.63"``); predicted position is a
    qualitative label (``"left"``).  We discretise the GT coordinates into
    the same qualitative bins before comparison.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ======================================================================
# ID alignment helpers
# ======================================================================

_COLOUR_WORDS = {
    "red", "blue", "green", "yellow", "orange", "purple", "pink",
    "cyan", "white", "black", "brown", "gray", "grey", "magenta",
}


def _extract_colour(text: str) -> Optional[str]:
    """Return the first recognisable colour word in *text* (lower-cased)."""
    for word in text.lower().replace("_", " ").split():
        if word in _COLOUR_WORDS:
            return word
    return None


def _build_id_mapping(
    pred_nodes: Dict[str, Dict],
    gt_nodes: Dict[str, Dict],
) -> Dict[str, str]:
    """Build a mapping ``gt_id → pred_id`` using colour as the join key.

    GT nodes carry a ``color`` field (e.g. ``"red"``).  Predicted nodes
    often encode the colour in their ``id`` (e.g. ``"ball_red"``).

    Returns a dict that maps each matchable GT node id to the corresponding
    predicted node id.
    """
    if set(pred_nodes) & set(gt_nodes):
        return {gid: gid for gid in set(pred_nodes) & set(gt_nodes)}

    gt_by_colour: Dict[str, str] = {}
    for gid, gnode in gt_nodes.items():
        c = (gnode.get("color") or "").lower()
        if c:
            gt_by_colour[c] = gid

    pred_by_colour: Dict[str, str] = {}
    for pid, pnode in pred_nodes.items():
        c = _extract_colour(pid) or _extract_colour(
            pnode.get("color", "") or pnode.get("class", "")
        )
        if c:
            pred_by_colour[c] = pid

    mapping: Dict[str, str] = {}
    for colour in set(gt_by_colour) & set(pred_by_colour):
        mapping[gt_by_colour[colour]] = pred_by_colour[colour]
    return mapping


def _aligned_node_pairs(
    predicted_sg: Dict[str, Any],
    ground_truth_sg: Dict[str, Any],
) -> List[Tuple[Dict, Dict]]:
    """Return ``[(pred_node, gt_node), ...]`` for all colour-matched nodes."""
    pred_nodes = {n["id"]: n for n in predicted_sg.get("nodes", [])}
    gt_nodes = {n["id"]: n for n in ground_truth_sg.get("nodes", [])}
    mapping = _build_id_mapping(pred_nodes, gt_nodes)
    pairs = []
    for gt_id, pred_id in mapping.items():
        pairs.append((pred_nodes[pred_id], gt_nodes[gt_id]))
    return pairs


# ======================================================================
# Position discretisation
# ======================================================================

def _discretise_coord(val_str: str, axis: str = "x") -> str:
    """Convert a coordinate value to a qualitative bin.

    If the value is already a qualitative label (left/center/right or
    top/middle/bottom) it is returned as-is.  Numeric strings are
    discretised using CoPhy *image-space* coordinates (both axes
    negated from 3D: arena ≈ [-5, 5]).
    """
    if not isinstance(val_str, str):
        return "unknown"
    cleaned = val_str.lower().strip()

    _X_LABELS = {"left", "center", "right"}
    _Y_LABELS = {"top", "middle", "bottom"}
    if cleaned in _X_LABELS or cleaned in _Y_LABELS:
        return cleaned

    try:
        v = float(cleaned)
    except (ValueError, TypeError):
        return cleaned

    third = 5.0 / 3.0  # ~1.67
    if axis == "x":
        if v < -third:
            return "left"
        elif v > third:
            return "right"
        return "center"
    else:
        if v > third:
            return "top"
        elif v < -third:
            return "bottom"
        return "middle"


# ======================================================================
# Velocity-direction normalisation
# ======================================================================

_DIR_ALIASES = {
    "rightward": "right", "leftward": "left",
    "upward": "up", "downward": "down",
    "forward": "up", "backward": "down",
}


def _normalise_direction(raw: str) -> set:
    """Return a canonical *set* of atomic direction tokens.

    Handles compound directions like ``"upward and rightward"`` and
    simple ones like ``"right, forward"``.
    """
    tokens = set()
    for word in re.split(r"[,\s]+", raw.lower()):
        word = word.strip()
        if word in ("and", "to", "the", "toward", "towards", ""):
            continue
        tokens.add(_DIR_ALIASES.get(word, word))
    tokens.discard("stationary")
    return tokens


# ======================================================================
# Scene-graph metrics
# ======================================================================

def momentum_violation_rate(
    predicted_sg: Dict[str, Any],
    ground_truth_sg: Dict[str, Any],
) -> float:
    """Fraction of matched objects whose velocity (direction OR magnitude)
    differs between predicted and ground-truth scene graphs."""
    pairs = _aligned_node_pairs(predicted_sg, ground_truth_sg)
    if not pairs:
        return 0.0

    violations = 0
    for pred, gt in pairs:
        pred_dirs = _normalise_direction(pred.get("velocity_direction", ""))
        gt_dirs = _normalise_direction(gt.get("velocity_direction", ""))
        pred_mag = pred.get("velocity_magnitude", "").lower()
        gt_mag = gt.get("velocity_magnitude", "").lower()

        if pred_dirs != gt_dirs or pred_mag != gt_mag:
            violations += 1

    return violations / len(pairs)


def qualitative_position_accuracy(
    predicted_sg: Dict[str, Any],
    ground_truth_sg: Dict[str, Any],
) -> float:
    """Accuracy of predicted qualitative position bins vs GT.

    GT numeric coordinates are discretised into the same qualitative
    vocabulary that the VLM typically uses (left/center/right,
    top/middle/bottom).
    """
    pairs = _aligned_node_pairs(predicted_sg, ground_truth_sg)
    if not pairs:
        return 0.0

    correct = 0
    for pred, gt in pairs:
        pred_pos = pred.get("position", {})
        gt_pos = gt.get("position", {})

        pred_x = pred_pos.get("x", "").lower().strip()
        pred_y = pred_pos.get("y", "").lower().strip()
        gt_x = _discretise_coord(gt_pos.get("x", ""), axis="x")
        gt_y = _discretise_coord(gt_pos.get("y", ""), axis="y")

        if pred_x == gt_x and pred_y == gt_y:
            correct += 1

    return correct / len(pairs)


def collision_direction_accuracy(
    predicted_sg: Dict[str, Any],
    ground_truth_sg: Dict[str, Any],
) -> float:
    """After a close-approach / collision event, check if the predicted
    post-collision velocity directions are correct.

    CoPhy GT edges use ``approaching`` / ``receding`` with a
    ``_distance_3d`` field.  We treat ``approaching + distance < 1.0``
    (or ``distance == "near"``) as a collision-like event.
    """
    gt_nodes = {n["id"]: n for n in ground_truth_sg.get("nodes", [])}
    pred_nodes = {n["id"]: n for n in predicted_sg.get("nodes", [])}
    mapping = _build_id_mapping(pred_nodes, gt_nodes)

    gt_colliding_ids: set = set()
    for edge in ground_truth_sg.get("edges", []):
        rel = edge.get("relation", "")
        dist = edge.get("_distance_3d", edge.get("distance_3d", 999))
        dist_label = edge.get("distance", "")

        is_collision = (
            rel == "colliding"
            or (rel == "approaching" and (
                (isinstance(dist, (int, float)) and dist < 1.0)
                or dist_label == "near"
            ))
        )
        if is_collision:
            gt_colliding_ids.add(edge["from"])
            gt_colliding_ids.add(edge["to"])

    if not gt_colliding_ids:
        return 1.0  # no collision → vacuously correct

    evaluated = 0
    correct = 0
    for gt_id in gt_colliding_ids:
        pred_id = mapping.get(gt_id)
        if pred_id and pred_id in pred_nodes and gt_id in gt_nodes:
            evaluated += 1
            p_dirs = _normalise_direction(
                pred_nodes[pred_id].get("velocity_direction", ""))
            g_dirs = _normalise_direction(
                gt_nodes[gt_id].get("velocity_direction", ""))
            if p_dirs == g_dirs:
                correct += 1

    return correct / evaluated if evaluated > 0 else 1.0


# ======================================================================
# Image quality metrics
# ======================================================================

def compute_ssim_psnr(
    generated_frames: List[Any],
    gt_frames: List[Any],
) -> Dict[str, float]:
    """Compute per-frame SSIM and PSNR, return averages.

    Falls back gracefully if ``skimage`` is not installed.
    """
    try:
        from skimage.metrics import structural_similarity, peak_signal_noise_ratio
    except ImportError:
        logger.warning("scikit-image not installed; SSIM/PSNR skipped.")
        return {"ssim": -1.0, "psnr": -1.0}

    n = min(len(generated_frames), len(gt_frames))
    ssims, psnrs = [], []
    for i in range(n):
        gen_arr = np.array(generated_frames[i].convert("RGB"))
        gt_arr = np.array(gt_frames[i].convert("RGB"))
        if gen_arr.shape != gt_arr.shape:
            from PIL import Image
            generated_frames[i] = generated_frames[i].resize(
                gt_frames[i].size, Image.LANCZOS)
            gen_arr = np.array(generated_frames[i].convert("RGB"))

        ssims.append(structural_similarity(
            gt_arr, gen_arr, channel_axis=2, data_range=255))
        psnrs.append(peak_signal_noise_ratio(
            gt_arr, gen_arr, data_range=255))

    return {
        "ssim": float(np.mean(ssims)) if ssims else -1.0,
        "psnr": float(np.mean(psnrs)) if psnrs else -1.0,
        "per_step_ssim": [float(v) for v in ssims],
        "per_step_psnr": [float(v) for v in psnrs],
    }


def compute_lpips(
    generated_frames: List[Any],
    gt_frames: List[Any],
) -> float:
    """Compute average LPIPS (lower is better).

    Requires ``lpips`` and ``torch``.  Returns −1 if unavailable.
    """
    try:
        import torch
        import lpips as lpips_lib
        from torchvision import transforms
    except ImportError:
        logger.warning("lpips / torch not installed; LPIPS skipped.")
        return -1.0

    loss_fn = lpips_lib.LPIPS(net="alex", verbose=False)
    loss_fn.eval()

    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])

    n = min(len(generated_frames), len(gt_frames))
    scores = []
    with torch.no_grad():
        for i in range(n):
            gen_t = transform(generated_frames[i].convert("RGB")).unsqueeze(0)
            gt_t = transform(gt_frames[i].convert("RGB")).unsqueeze(0)
            gen_t = gen_t * 2 - 1
            gt_t = gt_t * 2 - 1
            scores.append(loss_fn(gen_t, gt_t).item())

    return float(np.mean(scores)) if scores else -1.0


def compute_fid(
    generated_frames: List[Any],
    ground_truth_frames: List[Any],
) -> float:
    """Compute FID between generated and ground-truth frame sets.

    Requires ``torchmetrics``.  Returns -1.0 if unavailable.
    """
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        import torch
        from torchvision import transforms

        fid_metric = FrechetInceptionDistance(feature=2048)

        transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
        ])

        def _to_uint8_tensor(imgs):
            tensors = [transform(img.convert("RGB")) for img in imgs]
            batch = torch.stack(tensors)
            return (batch * 255).to(torch.uint8)

        fid_metric.update(_to_uint8_tensor(ground_truth_frames), real=True)
        fid_metric.update(_to_uint8_tensor(generated_frames), real=False)
        return fid_metric.compute().item()

    except ImportError:
        logger.warning("torchmetrics not installed; FID computation skipped.")
        return -1.0


# ======================================================================
# Composite score
# ======================================================================

def phys_score(
    momentum_vr: float,
    position_acc: float,
    collision_acc: float,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    """Composite physics consistency score (higher is better)."""
    w = weights or {"momentum": 0.4, "position": 0.3, "collision": 0.3}
    score = (
        w["momentum"] * (1.0 - momentum_vr)
        + w["position"] * position_acc
        + w["collision"] * collision_acc
    )
    return float(np.clip(score, 0, 1))


# ======================================================================
# Main entry point
# ======================================================================

def compute_metrics(
    predicted_sgs: List[Dict[str, Any]],
    ground_truth_sgs: List[Dict[str, Any]],
    generated_frames: Optional[List[Any]] = None,
    gt_frames: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Compute all metrics for a rollout sequence.

    Args:
        predicted_sgs: List of predicted SceneGraphs.
        ground_truth_sgs: List of ground-truth SceneGraphs (same length).
        generated_frames: Optional list of generated PIL Images.
        gt_frames: Optional list of ground-truth PIL Images.
    Returns:
        Dict with all metric values.
    """
    n = min(len(predicted_sgs), len(ground_truth_sgs))
    mvrs, poss, cols = [], [], []

    for i in range(n):
        mvrs.append(momentum_violation_rate(predicted_sgs[i], ground_truth_sgs[i]))
        poss.append(qualitative_position_accuracy(predicted_sgs[i], ground_truth_sgs[i]))
        cols.append(collision_direction_accuracy(predicted_sgs[i], ground_truth_sgs[i]))

    avg_mvr = float(np.mean(mvrs)) if mvrs else 0.0
    avg_pos = float(np.mean(poss)) if poss else 0.0
    avg_col = float(np.mean(cols)) if cols else 0.0

    results: Dict[str, Any] = {
        "momentum_violation_rate": avg_mvr,
        "position_accuracy": avg_pos,
        "collision_direction_accuracy": avg_col,
        "phys_score": phys_score(avg_mvr, avg_pos, avg_col),
        "per_step_momentum_violation": mvrs,
        "per_step_position_accuracy": poss,
        "per_step_collision_accuracy": cols,
        "num_steps_evaluated": n,
    }

    if generated_frames and gt_frames:
        results["fid"] = compute_fid(generated_frames, gt_frames)

        sp = compute_ssim_psnr(generated_frames, gt_frames)
        results["ssim"] = sp["ssim"]
        results["psnr"] = sp["psnr"]
        results["per_step_ssim"] = sp.get("per_step_ssim", [])
        results["per_step_psnr"] = sp.get("per_step_psnr", [])

        results["lpips"] = compute_lpips(generated_frames, gt_frames)

    return results
