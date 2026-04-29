"""CoPhy samples for SlotWorldModel: frames + cached M1/M2/M3 JSON artifacts."""

from __future__ import annotations

import json
import re
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image

from .config import SlotWorldConfig

logger = logging.getLogger(__name__)

_COLOR_WORDS = [
    "red", "blue", "green", "yellow", "orange", "purple", "brown",
    "white", "black", "gray", "grey", "cyan", "magenta", "pink", "gold", "silver",
]

_REL_TO_IDX: Dict[str, int] = {
    "": 0,
    "no_interaction": 0,
    "approaching": 1,
    "receding": 2,
    "colliding": 3,
    "beside": 4,
    "touching": 5,
    "stacked_on": 6,
    "above": 7,
    "below": 8,
    "occluding": 9,
    "moving_together": 10,
    "following": 11,
}

_DIST_TO_IDX = {"": 0, "near": 1, "medium": 2, "far": 3, "unknown": 0}

_TTC_TO_IDX = {
    "": 0,
    "imminent": 1,
    "1-2 frames": 2,
    "1-2": 2,
    "5+ frames": 3,
    "5+": 3,
    "never": 4,
}


def _color_index(obj: Dict[str, Any], max_colors: int) -> int:
    oid = (obj.get("object_id") or "").lower()
    desc = (obj.get("visual_description") or "").lower()
    for i, c in enumerate(_COLOR_WORDS, start=1):
        if c in oid or c in desc:
            return min(i, max_colors)
    return 1


def _hash_bucket(s: str, high: int) -> int:
    if not s:
        return 1
    return (hash(s) % max(1, high - 1)) + 1


def _elasticity_scalar(attr: Dict[str, Any]) -> float:
    e = (attr.get("elasticity") or attr.get("elasticity_precise") or "medium")
    if isinstance(e, (int, float)):
        return float(e)
    e = str(e).lower()
    if "high" in e:
        return 0.85
    if "low" in e:
        return 0.2
    return 0.5


def _material_bucket(material: Any, max_m: int) -> int:
    if material is None:
        return 1
    if isinstance(material, dict):
        material = json.dumps(material, sort_keys=True)
    return _hash_bucket(str(material).lower(), max_m)


def _shape_bucket(shape: Any, max_s: int) -> int:
    s = str(shape or "sphere").lower()
    if "sphere" in s or "ball" in s:
        return min(1, max_s)
    return min(2, max_s)


def _mass_bucket(obj: Dict[str, Any], max_mass: int) -> int:
    a = obj.get("attributes") or {}
    r = a.get("mass_rank")
    if r is None:
        return 4
    r = int(r)
    return max(1, min(r, max_mass))


def _size_bucket(obj: Dict[str, Any], max_sz: int) -> int:
    return 1


def _rel_idx(name: str, max_rel: int) -> int:
    k = (name or "").strip().lower()
    v = _REL_TO_IDX.get(k)
    if v is not None:
        return min(v, max_rel)
    return min(abs(_hash_bucket(k, max_rel + 1)), max_rel)


def _dist_idx(label: Any) -> int:
    s = str(label or "").strip().lower()
    return _DIST_TO_IDX.get(s, 2 if "med" in s else 3 if "far" in s else 1 if "near" in s else 0)


def _ttc_idx(label: Any) -> int:
    s = str(label or "").strip().lower()
    for key, v in _TTC_TO_IDX.items():
        if key and key in s:
            return v
    if "never" in s:
        return 4
    if "5+" in s:
        return 3
    if "1-2" in s or "2" in s[:3]:
        return 2
    if "imminent" in s:
        return 1
    return 0


def _load_scene_graphs(bundle: Path) -> List[Dict[str, Any]]:
    p = bundle / "scene_graphs.json"
    if not p.is_file():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def _sg_index_for_frame(t: int, T: int, n_sg: int) -> int:
    if n_sg <= 0:
        return 0
    if T <= 1:
        return 0
    return min(int(t * n_sg / T), n_sg - 1)


def _build_edge_tensors(
    scene_graphs: List[Dict[str, Any]],
    id_order: List[str],
    obj_meta: List[Dict[str, Any]],
    T: int,
    cfg: SlotWorldConfig,
) -> Dict[str, torch.Tensor]:
    N = len(id_order)
    idx_of = {oid: i for i, oid in enumerate(id_order)}
    mats = []
    ranks = []
    for meta in obj_meta:
        a = meta.get("attributes") or {}
        mats.append(str(a.get("material", "")).lower())
        ranks.append(float(a.get("mass_rank", 1) or 1))

    rel_t = torch.zeros(T, N, N, dtype=torch.long)
    dist_t = torch.zeros(T, N, N, dtype=torch.long)
    ttc_t = torch.zeros(T, N, N, dtype=torch.long)
    mr_t = torch.zeros(T, N, N)
    sm_t = torch.zeros(T, N, N)

    n_sg = len(scene_graphs)
    for t in range(T):
        sgi = _sg_index_for_frame(t, T, n_sg)
        sg = scene_graphs[sgi] if n_sg else {"edges": []}
        # default: no typed relation (0), distance 0
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                mi, mj = max(ranks[i], 1e-3), max(ranks[j], 1e-3)
                mr_t[t, i, j] = mi / (mi + mj)
                sm_t[t, i, j] = 1.0 if mats[i] == mats[j] and mats[i] else 0.0
        for e in sg.get("edges", []) or []:
            a = str(e.get("from", ""))
            b = str(e.get("to", ""))
            if a not in idx_of or b not in idx_of:
                continue
            i, j = idx_of[a], idx_of[b]
            rel_t[t, i, j] = _rel_idx(str(e.get("relation", "")), cfg.num_relation_types)
            dist_t[t, i, j] = _dist_idx(e.get("distance"))
            ttc_t[t, i, j] = _ttc_idx(e.get("estimated_time_to_contact"))
            mi, mj = max(ranks[i], 1e-3), max(ranks[j], 1e-3)
            mr_t[t, i, j] = mi / (mi + mj)
            sm_t[t, i, j] = 1.0 if mats[i] == mats[j] and mats[i] else 0.0
    return {
        "rel_type": rel_t,
        "dist_bucket": dist_t,
        "ttc_bucket": ttc_t,
        "mass_ratio": mr_t,
        "same_mat": sm_t,
    }


def _build_attrs_tensors(
    objects: List[Dict[str, Any]],
    cfg: SlotWorldConfig,
) -> Dict[str, torch.Tensor]:
    N = len(objects)
    colors = []
    materials = []
    shapes = []
    masses = []
    sizes = []
    scalars = []
    for obj in objects:
        a = obj.get("attributes") or {}
        colors.append(_color_index(obj, cfg.num_colors))
        materials.append(_material_bucket(a.get("material"), cfg.num_materials))
        shapes.append(_shape_bucket(a.get("shape"), cfg.num_shapes))
        masses.append(_mass_bucket(obj, cfg.mass_buckets))
        sizes.append(_size_bucket(obj, cfg.size_buckets))
        scalars.append([
            _elasticity_scalar(a),
            float(a.get("mass_rank", 1) or 1) / float(cfg.mass_buckets),
        ])
    return {
        "color": torch.tensor(colors, dtype=torch.long),
        "material": torch.tensor(materials, dtype=torch.long),
        "shape": torch.tensor(shapes, dtype=torch.long),
        "mass": torch.tensor(masses, dtype=torch.long),
        "size": torch.tensor(sizes, dtype=torch.long),
        "scalars": torch.tensor(scalars, dtype=torch.float32),
        "mask": torch.ones(N, dtype=torch.bool),
    }


class CophySlotWorldDataset(torch.utils.data.Dataset):
    """One row per video: frames from CoPhy ``ballsCF/<id>/frames`` + LLM artifacts bundle."""

    def __init__(
        self,
        cfg: SlotWorldConfig,
        cophy_root: Path,
        entries: List[Dict[str, str]],
        rule_emb_cache_dir: Path,
    ):
        """
        entries: each dict has keys:
          ``video_key`` (e.g. ``342_72``),
          ``bundle_dir`` (directory with attribute_db.json, rule_db.json, scene_graphs.json),
          ``rule_cache_key`` (optional filename stem for cache; default ``cophy_ballsCF_<video_key>``)
        """
        cfg.resolve()
        self.cfg = cfg
        self.cophy_root = Path(cophy_root)
        self.rule_emb_cache_dir = Path(rule_emb_cache_dir)
        self.entries = entries

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        ent = self.entries[index]
        video_key = ent["video_key"]
        bundle = Path(ent["bundle_dir"])
        cache_key = ent.get("rule_cache_key") or f"cophy_ballsCF_{video_key}"
        cache_path = self.rule_emb_cache_dir / f"{cache_key}.pt"
        if not cache_path.is_file():
            raise FileNotFoundError(
                f"Missing rule embedding cache {cache_path}. "
                f"Run: python scripts/cache_rule_text_embeddings.py --bundle {bundle} "
                f"--out {cache_path}"
            )

        video = self._load_video_tensor(video_key)
        attr_path = bundle / "attribute_db.json"
        if not attr_path.is_file():
            raise FileNotFoundError(attr_path)
        attr_db = json.loads(attr_path.read_text(encoding="utf-8"))
        objects = attr_db.get("objects") or []
        if not objects:
            raise ValueError(f"No objects in {attr_path}")

        attrs = _build_attrs_tensors(objects, self.cfg)
        id_order = [str(o.get("object_id", f"obj_{i}")) for i, o in enumerate(objects)]
        sgs = _load_scene_graphs(bundle)
        T = video.shape[0]
        edges = _build_edge_tensors(sgs, id_order, objects, T, self.cfg)

        rule_payload = torch.load(cache_path, map_location="cpu", weights_only=False)

        return {
            "video": video,
            "attrs": attrs,
            "edges": edges,
            "rule_flag_ids": rule_payload["rule_flag_ids"].long(),
            "rule_mask": rule_payload["rule_mask"].bool(),
            "rule_text_emb": rule_payload["rule_text_emb"].float(),
            "video_id": cache_key,
        }

    def _load_video_tensor(self, video_key: str) -> torch.Tensor:
        fd = self.cophy_root / "ballsCF" / video_key / "frames"
        paths = sorted(fd.glob("*.png")) + sorted(fd.glob("*.jpg"))
        if not paths:
            raise FileNotFoundError(fd)
        T_need = self.cfg.num_observation_frames + self.cfg.num_rollout_frames
        paths = paths[:T_need]
        if len(paths) < T_need:
            logger.warning("%s: only %d frames (need %d); repeating last", video_key, len(paths), T_need)
        import torchvision.transforms as T

        tfm = T.Compose([T.Resize((self.cfg.image_size, self.cfg.image_size)), T.ToTensor()])
        imgs = [tfm(Image.open(p).convert("RGB")) for p in paths]
        while len(imgs) < T_need:
            imgs.append(imgs[-1].clone())
        return torch.stack(imgs[:T_need], dim=0)


def collate_slot_batch(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pad rule tensors to max length in batch."""
    B = len(items)
    video = torch.stack([it["video"] for it in items], dim=0)

    def stack_dict(key: str) -> Dict[str, torch.Tensor]:
        return {k: torch.stack([it[key][k] for it in items], dim=0) for k in items[0][key]}

    attrs = stack_dict("attrs")
    edges_d: Dict[str, torch.Tensor] = {}
    for k in items[0]["edges"]:
        edges_d[k] = torch.stack([it["edges"][k] for it in items], dim=0)

    max_r = max(it["rule_flag_ids"].shape[0] for it in items)
    Rdim = items[0]["rule_text_emb"].shape[-1]
    rule_flag_ids = torch.zeros(B, max_r, dtype=torch.long)
    rule_mask = torch.zeros(B, max_r, dtype=torch.bool)
    rule_text_emb = torch.zeros(B, max_r, Rdim)
    for b, it in enumerate(items):
        r = it["rule_flag_ids"].shape[0]
        rule_flag_ids[b, :r] = it["rule_flag_ids"]
        rule_mask[b, :r] = it["rule_mask"]
        rule_text_emb[b, :r] = it["rule_text_emb"]

    return {
        "video": video,
        "attrs": attrs,
        "edges": edges_d,
        "rule_flag_ids": rule_flag_ids,
        "rule_mask": rule_mask,
        "rule_text_emb": rule_text_emb,
        "video_id": [it["video_id"] for it in items],
    }
