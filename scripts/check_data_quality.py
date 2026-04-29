#!/usr/bin/env python3
"""Data quality check for processed CoPhy and CLEVRER datasets."""

import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

COPHY_ROOT = "data/processed/cophy3"
CLEVRER_ROOT = "data/processed/clevrer/train"


def check_cophy():
    print("=" * 60)
    print("CoPhy Data Quality Check")
    print("=" * 60)

    idx_path = Path(COPHY_ROOT) / "index.json"
    if not idx_path.exists():
        print(f"  [SKIP] {idx_path} not found")
        return

    with open(idx_path) as f:
        index = json.load(f)
    print(f"  Total samples in index: {len(index)}")

    ok, bad = 0, 0
    n_objects_dist = Counter()
    n_collisions = []
    n_frames = []
    masses_seen = []

    for entry in index:
        jp = Path(entry["json_path"])
        if not jp.exists():
            bad += 1
            continue

        with open(jp) as f:
            sample = json.load(f)

        issues = []
        meta = sample.get("meta", {})

        # Check frames directory
        fdir = Path(sample.get("frames_dir", jp.parent / "frames"))
        if not fdir.exists():
            fdir = jp.parent / "frames"
        if fdir.exists():
            fc = len(list(fdir.glob("*.png")))
            if fc == 0:
                issues.append("no frames")
            n_frames.append(fc)
        else:
            issues.append("frames_dir missing")

        # Check attributes
        attrs = sample.get("attribute_gt", {})
        objs = attrs.get("objects", [])
        n_objects_dist[len(objs)] += 1
        for o in objs:
            if o.get("mass") is not None:
                masses_seen.append(o["mass"])

        # Check scene graphs
        sgs = sample.get("scene_graphs_ab", [])
        if len(sgs) == 0:
            issues.append("empty scene_graphs_ab")

        # Check collisions
        cols = sample.get("collision_events", [])
        n_collisions.append(len(cols))

        if issues:
            bad += 1
            print(f"    ISSUE [{entry['sample_id']}]: {issues}")
        else:
            ok += 1

    print(f"\n  Results: {ok} OK, {bad} issues")
    print(f"  Objects distribution: {dict(n_objects_dist)}")
    if n_frames:
        print(f"  Frames: min={min(n_frames)}, max={max(n_frames)}, avg={sum(n_frames)/len(n_frames):.0f}")
    if n_collisions:
        print(f"  Collisions: min={min(n_collisions)}, max={max(n_collisions)}, avg={sum(n_collisions)/len(n_collisions):.1f}")
    if masses_seen:
        mass_vals = sorted(set(round(m, 1) for m in masses_seen))
        print(f"  Unique mass values: {mass_vals}")
    print()


def check_clevrer():
    print("=" * 60)
    print("CLEVRER Data Quality Check")
    print("=" * 60)

    idx_path = Path(CLEVRER_ROOT) / "index.json"
    if not idx_path.exists():
        print(f"  [SKIP] {idx_path} not found")
        return

    with open(idx_path) as f:
        index = json.load(f)
    print(f"  Total samples in index: {len(index)}")

    ok, bad = 0, 0
    n_objects_dist = Counter()
    n_collisions = []
    n_sg_frames = []
    materials_seen = Counter()

    for entry in index:
        jp = Path(entry["json_path"])
        if not jp.exists():
            bad += 1
            continue

        with open(jp) as f:
            sample = json.load(f)

        issues = []
        meta = sample.get("meta", {})

        # Check frames
        fdir = Path(sample.get("frames_dir", jp.parent / "frames"))
        if not fdir.exists():
            fdir = jp.parent / "frames"
        if fdir.exists():
            fc = len(list(fdir.glob("*.png")))
            if fc == 0:
                issues.append("no frames")
        else:
            issues.append("frames_dir missing")

        # Check attributes
        attrs = sample.get("attribute_gt", {})
        objs = attrs.get("objects", [])
        n_objects_dist[len(objs)] += 1
        for o in objs:
            mat = o.get("material")
            if mat:
                materials_seen[mat] += 1

        # Check scene graphs
        sgs = sample.get("scene_graphs", [])
        n_sg_frames.append(len(sgs))
        if len(sgs) == 0:
            issues.append("empty scene_graphs")

        # Check collisions
        cols = sample.get("collision_events", [])
        n_collisions.append(len(cols))

        if issues:
            bad += 1
            scene_idx = entry.get("scene_index", "?")
            print(f"    ISSUE [scene_{scene_idx}]: {issues}")
        else:
            ok += 1

    print(f"\n  Results: {ok} OK, {bad} issues")
    print(f"  Objects distribution: {dict(sorted(n_objects_dist.items()))}")
    if n_sg_frames:
        print(f"  Scene graph frames: min={min(n_sg_frames)}, max={max(n_sg_frames)}, avg={sum(n_sg_frames)/len(n_sg_frames):.0f}")
    if n_collisions:
        print(f"  Collisions per video: min={min(n_collisions)}, max={max(n_collisions)}, avg={sum(n_collisions)/len(n_collisions):.1f}")
    print(f"  Material distribution: {dict(materials_seen)}")
    print()


if __name__ == "__main__":
    check_cophy()
    check_clevrer()
    print("Quality check complete.")
