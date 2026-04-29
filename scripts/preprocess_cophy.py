#!/usr/bin/env python3
"""
CoPhy dataset preprocessor.

Reads raw CoPhy directory structure (with rgb.mp4, states.npy, confounders.npy, etc.)
and produces a unified processed output:

    processed/cophy/{scenario}/{num_balls}/{sample_id}/
        ├── frames/          # extracted PNGs
        ├── sample.json      # unified metadata + GT

Usage:
    python scripts/preprocess_cophy.py \
        --raw_root /path/to/cophy \
        --output_root /path/to/processed/cophy \
        --scenarios ballsCF collisionCF \
        --sample_every 1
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


# ---- Frame extraction ----

def extract_frames(video_path: str, output_dir: str, sample_every: int = 1) -> int:
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frame_idx, saved = 0, 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_every == 0:
            cv2.imwrite(os.path.join(output_dir, f"frame_{saved:04d}.png"), frame)
            saved += 1
        frame_idx += 1
    cap.release()
    return saved


# ---- Attribute GT ----

def build_attribute_gt(sample_dir: Path, scenario: str) -> dict:
    confounders = np.load(sample_dir / "confounders.npy")

    # Support both COLORS.txt (generated) and colors.txt (some versions)
    for cname in ("COLORS.txt", "colors.txt"):
        colors_path = sample_dir / cname
        if not colors_path.exists():
            colors_path = sample_dir / "ab" / cname
        if colors_path.exists():
            break
    if colors_path.exists():
        raw_text = colors_path.read_text().strip()
        # Handle Python list format: "['red', 'green', 'blue']"
        if raw_text.startswith("["):
            import ast
            colors = ast.literal_eval(raw_text)
        else:
            colors = [l.strip() for l in raw_text.splitlines() if l.strip()]
    else:
        colors = [f"object_{i}" for i in range(confounders.shape[0])]

    # Normalize confounders to 2D: (K,) → (K, 1) or already (K, D)
    if confounders.ndim == 1:
        confounders = confounders.reshape(-1, 1)

    num_objects = min(len(colors), confounders.shape[0])
    masses = confounders[:num_objects, 0].astype(float)
    mass_ranks = (np.argsort(np.argsort(masses)) + 1).tolist()

    objects = []
    for i in range(num_objects):
        obj: dict = {
            "object_id": f"obj_{i}",
            "color": colors[i],
            "mass": float(masses[i]),
            "mass_rank": mass_ranks[i],
        }
        if confounders.shape[1] > 1:
            second_val = float(confounders[i, 1])
            if "ball" in scenario.lower():
                obj["restitution"] = second_val
            elif "block" in scenario.lower():
                obj["friction"] = second_val
            elif "collision" in scenario.lower():
                obj["initial_speed"] = second_val
            else:
                obj["confounder_1"] = second_val

        objects.append(obj)

    # Pairwise mass relations
    pairwise = []
    for i in range(num_objects):
        for j in range(i + 1, num_objects):
            r = masses[i] / masses[j] if masses[j] > 0 else float("inf")
            if r > 1.05:
                pairwise.append(f"obj_{i}({colors[i]}) is {r:.1f}x heavier than obj_{j}({colors[j]})")
            elif r < 0.95:
                pairwise.append(f"obj_{i}({colors[i]}) is {1/r:.1f}x lighter than obj_{j}({colors[j]})")
            else:
                pairwise.append(f"obj_{i}({colors[i]}) ≈ obj_{j}({colors[j]}) in mass")
    return {"objects": objects, "pairwise_mass_relations": pairwise}


# ---- Scene-graph sequence from states.npy + bboxes.npy ----

def build_scene_graphs(sample_dir: Path, seq: str = "ab") -> list:
    seq_dir = sample_dir / seq
    states_path = seq_dir / "states.npy"
    if not states_path.exists():
        return []
    states = np.load(states_path)  # (T, K, 13)
    bbox_path = seq_dir / "bboxes.npy"
    bboxes = np.load(bbox_path) if bbox_path.exists() else None

    colors = None
    for cname in ("COLORS.txt", "colors.txt"):
        for base in (sample_dir, seq_dir):
            cp = base / cname
            if cp.exists():
                raw_text = cp.read_text().strip()
                if raw_text.startswith("["):
                    import ast
                    colors = ast.literal_eval(raw_text)
                else:
                    colors = [l.strip() for l in raw_text.splitlines() if l.strip()]
                break
        if colors:
            break
    if not colors:
        colors = [f"obj_{k}" for k in range(states.shape[1])]

    T, K, _ = states.shape
    scene_graphs = []

    for t in range(T):
        nodes = []
        for k in range(K):
            pos = states[t, k, 0:3].tolist()
            quat = states[t, k, 3:7].tolist()
            vel = states[t, k, 7:10].tolist()
            ang_vel = states[t, k, 10:13].tolist()
            speed = float(np.linalg.norm(vel))
            bbox = bboxes[t, k].tolist() if bboxes is not None else None

            nodes.append({
                "object_id": f"obj_{k}",
                "color": colors[k] if k < len(colors) else f"obj_{k}",
                "position_3d": pos,
                "quaternion": quat,
                "velocity_3d": vel,
                "angular_velocity": ang_vel,
                "speed": round(speed, 4),
                "is_moving": speed > 0.05,
                "bbox_2d": bbox,
            })

        edges = _compute_edges(states[t], K)
        scene_graphs.append({"frame_idx": t, "nodes": nodes, "edges": edges})

    return scene_graphs


def _compute_edges(states_t: np.ndarray, K: int) -> list:
    edges = []
    for i in range(K):
        for j in range(i + 1, K):
            pi, pj = states_t[i, 0:3], states_t[j, 0:3]
            vi, vj = states_t[i, 7:10], states_t[j, 7:10]
            dist = float(np.linalg.norm(pi - pj))
            approaching = float(np.dot(vi - vj, pj - pi)) > 0
            edges.append({
                "from": f"obj_{i}",
                "to": f"obj_{j}",
                "distance_3d": round(dist, 4),
                "relation": "approaching" if approaching else "receding",
                "will_collide_soon": dist < 0.3 and approaching,
            })
    return edges


# ---- Collision detection from velocity jumps ----

def detect_collisions(states: np.ndarray, threshold: float = 0.3) -> list:
    T, K, _ = states.shape
    events = []
    for t in range(1, T):
        involved = []
        for k in range(K):
            dv = float(np.linalg.norm(states[t, k, 7:10] - states[t - 1, k, 7:10]))
            if dv > threshold:
                involved.append({
                    "object_id": f"obj_{k}",
                    "velocity_change": round(dv, 4),
                    "vel_before": states[t - 1, k, 7:10].tolist(),
                    "vel_after": states[t, k, 7:10].tolist(),
                })
        if len(involved) >= 2:
            events.append({
                "frame_idx": t,
                "involved_objects": [e["object_id"] for e in involved],
                "details": involved,
                "event_type": "collision",
            })
    return events


# ---- Build unified sample.json ----

def process_one_sample(
    sample_dir: Path, output_dir: Path, scenario: str, sample_every: int = 1
) -> dict | None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # Extract frames
    vid_path = sample_dir / "ab" / "rgb.mp4"
    if not vid_path.exists():
        return None
    frames_dir = output_dir / "frames"
    n_frames = extract_frames(str(vid_path), str(frames_dir), sample_every)
    if n_frames == 0:
        return None

    # Attribute GT
    conf_path = sample_dir / "confounders.npy"
    attr_gt = build_attribute_gt(sample_dir, scenario) if conf_path.exists() else None

    # Scene graphs
    states_path = sample_dir / "ab" / "states.npy"
    sg_ab = build_scene_graphs(sample_dir, "ab") if states_path.exists() else []

    # Collision events
    if states_path.exists():
        states = np.load(states_path)
        thr = 0.2 if "ball" in scenario.lower() else 0.5
        collisions = detect_collisions(states, threshold=thr)
    else:
        collisions = []

    # Counterfactual (optional)
    cd_states = sample_dir / "cd" / "states.npy"
    sg_cd = build_scene_graphs(sample_dir, "cd") if cd_states.exists() else []

    sample = {
        "meta": {
            "dataset": "CoPhy",
            "scenario": scenario,
            "sample_id": sample_dir.name,
            "num_objects": len(attr_gt["objects"]) if attr_gt else 0,
            "num_frames_ab": len(sg_ab),
            "num_extracted_frames": n_frames,
        },
        "attribute_gt": attr_gt,
        "scene_graphs_ab": sg_ab,
        "scene_graphs_cd": sg_cd,
        "collision_events": collisions,
        "frames_dir": str(frames_dir),
    }

    with open(output_dir / "sample.json", "w", encoding="utf-8") as f:
        json.dump(sample, f, ensure_ascii=False, indent=2)

    return sample


# ---- Batch processing ----

def process_all(raw_root: str, output_root: str, scenarios: list, sample_every: int = 1):
    raw_root = Path(raw_root)
    output_root = Path(output_root)
    index = []

    for scenario in scenarios:
        scenario_dir = raw_root / scenario
        if not scenario_dir.exists():
            print(f"[WARN] Scenario dir not found: {scenario_dir}, skipping")
            continue

        # ballsCF may have sub-dirs by ball count (2/, 3/, ...) or flat layout
        sample_dirs = []
        for child in sorted(scenario_dir.iterdir()):
            if not child.is_dir():
                continue
            # Check if this is a num-balls grouping dir (all digits)
            if child.name.isdigit():
                for sd in sorted(child.iterdir()):
                    if sd.is_dir() and (sd / "confounders.npy").exists():
                        sample_dirs.append((sd, f"{scenario}/{child.name}"))
            elif (child / "confounders.npy").exists():
                # Direct sample dir
                sample_dirs.append((child, scenario))
            else:
                # Might be another grouping level; recurse one more
                for sd in sorted(child.iterdir()):
                    if sd.is_dir() and (sd / "confounders.npy").exists():
                        sample_dirs.append((sd, f"{scenario}/{child.name}"))

        print(f"[{scenario}] Processing {len(sample_dirs)} samples...")
        for sd, prefix in tqdm(sample_dirs, desc=scenario):
            out = output_root / prefix / sd.name
            try:
                result = process_one_sample(sd, out, scenario, sample_every)
                if result:
                    index.append({
                        "sample_id": sd.name,
                        "scenario": scenario,
                        "json_path": str(out / "sample.json"),
                        "num_objects": result["meta"]["num_objects"],
                        "num_collisions": len(result["collision_events"]),
                    })
            except Exception as e:
                print(f"  [ERR] {sd}: {e}")

    with open(output_root / "index.json", "w") as f:
        json.dump(index, f, indent=2)
    print(f"Done. {len(index)} CoPhy samples → {output_root}")


def main():
    parser = argparse.ArgumentParser(description="CoPhy preprocessor")
    parser.add_argument("--raw_root", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--scenarios", nargs="+", default=["ballsCF", "collisionCF"])
    parser.add_argument("--sample_every", type=int, default=1)
    args = parser.parse_args()
    process_all(args.raw_root, args.output_root, args.scenarios, args.sample_every)


if __name__ == "__main__":
    main()
