#!/usr/bin/env python3
"""
CLEVRER dataset preprocessor.

Reads raw CLEVRER structure (videos/*.mp4 + annotations/*.json) and produces:

    processed/clevrer/{split}/scene_{idx:05d}/
        ├── frames/          # extracted PNGs (sampled)
        ├── sample.json      # unified metadata + GT

Usage:
    python scripts/preprocess_clevrer.py \
        --raw_root /path/to/clevrer \
        --output_root /path/to/processed/clevrer \
        --split train \
        --sample_every 5 \
        --max_samples 1000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


# ---- Material → physics mapping ----

MATERIAL_PHYSICS = {
    "metal": {"elasticity": "high", "restitution_estimate": 0.9, "surface": "smooth", "relative_density": "heavy"},
    "rubber": {"elasticity": "medium", "restitution_estimate": 0.5, "surface": "rough", "relative_density": "light"},
}
SHAPE_PHYSICS = {
    "sphere": {"rolling_friction": "low", "contact_type": "point"},
    "cube": {"rolling_friction": "high", "contact_type": "surface"},
    "cylinder": {"rolling_friction": "medium", "contact_type": "line"},
}


# ---- Frame extraction ----

def extract_frames(video_path: str, output_dir: str, sample_every: int = 5) -> list:
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frame_idx, saved = 0, 0
    info = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_every == 0:
            cv2.imwrite(os.path.join(output_dir, f"frame_{frame_idx:04d}.png"), frame)
            info.append({"saved_idx": saved, "original_frame_idx": frame_idx, "timestamp_sec": frame_idx / 25.0})
            saved += 1
        frame_idx += 1
    cap.release()
    return info


# ---- Attribute GT ----

def build_attribute_gt(annotation: dict) -> dict:
    objects = []
    for obj in annotation.get("object_property", []):
        mat = obj.get("material", "unknown")
        shape = obj.get("shape", "unknown")
        physics = {**MATERIAL_PHYSICS.get(mat, {}), **SHAPE_PHYSICS.get(shape, {})}
        objects.append({
            "object_id": obj["object_id"],
            "color": obj.get("color", "unknown"),
            "material": mat,
            "shape": shape,
            "inferred_physics": physics,
            "mass_rank": None,
        })
    return {
        "objects": objects,
        "dataset": "CLEVRER",
        "scene_index": annotation.get("scene_index"),
        "note": "No mass GT; elasticity inferred from material.",
    }


# ---- Scene graph sequence from motion_trajectory ----

def build_scene_graphs(annotation: dict, sample_every: int = 5) -> list:
    collision_lookup: dict = {}
    for col in annotation.get("collision", []):
        fid = col["frame_id"]
        collision_lookup.setdefault(fid, []).append(col)

    obj_props = {obj["object_id"]: obj for obj in annotation.get("object_property", [])}

    scene_graphs = []
    for frame_data in annotation.get("motion_trajectory", []):
        fid = frame_data["frame_id"]
        if fid % sample_every != 0:
            continue

        nodes = []
        for obj_state in frame_data.get("objects", []):
            if not obj_state.get("inside_camera_view", True):
                continue
            oid = obj_state["object_id"]
            props = obj_props.get(oid, {})
            vel = obj_state.get("velocity", [0, 0, 0])
            speed = float(np.linalg.norm(vel))

            nodes.append({
                "object_id": oid,
                "color": props.get("color", "unknown"),
                "material": props.get("material", "unknown"),
                "shape": props.get("shape", "unknown"),
                "location_3d": obj_state.get("location", [0, 0, 0]),
                "velocity_3d": vel,
                "angular_velocity": obj_state.get("angular_velocity", [0, 0, 0]),
                "speed": round(speed, 4),
                "velocity_direction": _vel_to_dir(vel),
                "is_moving": speed > 0.1,
            })

        edges = _build_edges(nodes)
        collisions_here = collision_lookup.get(fid, [])

        scene_graphs.append({
            "frame_id": fid,
            "sampled_idx": fid // sample_every,
            "timestamp_sec": round(fid / 25.0, 3),
            "nodes": nodes,
            "edges": edges,
            "collision_events": collisions_here,
            "has_collision": len(collisions_here) > 0,
        })

    return scene_graphs


def _vel_to_dir(vel: list) -> str:
    vx, vy, vz = vel
    speed = (vx ** 2 + vy ** 2 + vz ** 2) ** 0.5
    if speed < 0.1:
        return "stationary"
    dirs = []
    if abs(vx) > 0.2 * speed:
        dirs.append("right" if vx > 0 else "left")
    if abs(vy) > 0.2 * speed:
        dirs.append("forward" if vy > 0 else "backward")
    if abs(vz) > 0.1 * speed:
        dirs.append("up" if vz > 0 else "down")
    return ", ".join(dirs) if dirs else "slow"


def _build_edges(nodes: list) -> list:
    edges = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            pi = np.array(nodes[i]["location_3d"])
            pj = np.array(nodes[j]["location_3d"])
            d = float(np.linalg.norm(pi - pj))
            edges.append({
                "from": nodes[i]["object_id"],
                "to": nodes[j]["object_id"],
                "distance_3d": round(d, 3),
                "proximity": "near" if d < 1.5 else ("medium" if d < 3.0 else "far"),
            })
    return edges


# ---- Collision event list ----

def build_collision_events(annotation: dict) -> list:
    return [
        {
            "frame_id": c["frame_id"],
            "involved_objects": c["object_ids"],
            "location": c.get("location", []),
            "event_type": "collision",
        }
        for c in annotation.get("collision", [])
    ]


# ---- Unified sample.json ----

def process_one_video(
    annotation: dict,
    video_path: Path,
    output_dir: Path,
    sample_every: int = 5,
) -> dict | None:
    output_dir.mkdir(parents=True, exist_ok=True)

    frames_dir = output_dir / "frames"
    frames_info = extract_frames(str(video_path), str(frames_dir), sample_every)
    if not frames_info:
        return None

    attr_gt = build_attribute_gt(annotation)
    sgs = build_scene_graphs(annotation, sample_every)
    collisions = build_collision_events(annotation)

    sample = {
        "meta": {
            "dataset": "CLEVRER",
            "scene_index": annotation.get("scene_index"),
            "video_filename": annotation.get("video_filename"),
            "total_original_frames": 128,
            "fps": 25,
            "duration_sec": 5.0,
            "sample_every": sample_every,
            "num_sampled_frames": len(frames_info),
            "num_objects": len(annotation.get("object_property", [])),
            "num_collisions": len(collisions),
        },
        "attribute_gt": attr_gt,
        "scene_graphs": sgs,
        "collision_events": collisions,
        "frames_info": frames_info,
        "frames_dir": str(frames_dir),
    }

    with open(output_dir / "sample.json", "w", encoding="utf-8") as f:
        json.dump(sample, f, ensure_ascii=False, indent=2)
    return sample


# ---- Resolve video path (CLEVRER nests into 1000-video folders) ----

def _find_video(clevrer_root: Path, split: str, scene_idx: int, filename: str) -> Path | None:
    folder_start = (scene_idx // 1000) * 1000
    folder_end = folder_start + 1000
    sub = f"video_{folder_start:05d}-{folder_end:05d}"
    p = clevrer_root / "videos" / split / sub / filename
    if p.exists():
        return p
    # Flat fallback
    p2 = clevrer_root / "videos" / split / filename
    if p2.exists():
        return p2
    # Glob fallback
    matches = list((clevrer_root / "videos" / split).rglob(filename))
    return matches[0] if matches else None


# ---- Batch processing ----

def process_all(
    raw_root: str,
    output_root: str,
    split: str = "train",
    sample_every: int = 5,
    max_samples: int | None = None,
):
    raw_root = Path(raw_root)
    output_root = Path(output_root) / split
    output_root.mkdir(parents=True, exist_ok=True)

    # Support two annotation layouts:
    #   1) Single file: annotations/train.json (list of dicts)
    #   2) Per-video files: annotations/annotation_00000-01000/annotation_00000.json
    ann_single = raw_root / "annotations" / f"{split}.json"
    ann_dir = raw_root / "annotations"
    all_ann: list = []

    if ann_single.exists():
        with open(ann_single, "r") as f:
            all_ann = json.load(f)
    else:
        # Collect per-video JSONs from sub-folders
        for p in sorted(ann_dir.rglob("annotation_*.json")):
            if p.name.startswith("annotation_") and not p.name.startswith("annotation_train"):
                with open(p, "r") as f:
                    all_ann.append(json.load(f))

    if not all_ann:
        print(f"[ERR] No annotations found under {ann_dir}")
        sys.exit(1)

    if max_samples:
        all_ann = all_ann[:max_samples]

    print(f"[CLEVRER {split}] Processing {len(all_ann)} samples (sample_every={sample_every})...")

    index = []
    missing_video = 0

    for ann in tqdm(all_ann, desc=f"clevrer-{split}"):
        scene_idx = ann["scene_index"]
        video_name = ann.get("video_filename", f"video_{scene_idx:05d}.mp4")

        vpath = _find_video(raw_root, split, scene_idx, video_name)
        if vpath is None:
            missing_video += 1
            continue

        out_dir = output_root / f"scene_{scene_idx:05d}"
        try:
            result = process_one_video(ann, vpath, out_dir, sample_every)
            if result:
                index.append({
                    "scene_index": scene_idx,
                    "json_path": str(out_dir / "sample.json"),
                    "num_objects": result["meta"]["num_objects"],
                    "num_collisions": result["meta"]["num_collisions"],
                })
        except Exception as e:
            print(f"  [ERR] scene {scene_idx}: {e}")

    with open(output_root / "index.json", "w") as f:
        json.dump(index, f, indent=2)

    print(f"Done. {len(index)} CLEVRER samples processed → {output_root}")
    if missing_video:
        print(f"  ({missing_video} videos not found — download them first)")


def main():
    parser = argparse.ArgumentParser(description="CLEVRER preprocessor")
    parser.add_argument("--raw_root", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--sample_every", type=int, default=5)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()
    process_all(args.raw_root, args.output_root, args.split, args.sample_every, args.max_samples)


if __name__ == "__main__":
    main()
