"""Encode M2 ``rule_db.json`` rule descriptions → fixed-size tensors (cached on disk).

Uses ``transformers`` (already in project venv) with a MiniLM sentence model.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def _mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    summed = (last_hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return summed / denom


def encode_rule_texts(
    texts: List[str],
    model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: str = "cpu",
    max_length: int = 256,
) -> torch.Tensor:
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device)
    model.eval()
    enc = tok(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
        emb = _mean_pool(out.last_hidden_state, enc["attention_mask"])
    return emb.cpu()


def rule_name_to_flag_id(name: str, rule_flags: List[str]) -> int:
    """1-based index into ``rule_flags``, or 0 if unknown."""
    if not name:
        return 0
    key = name.strip().lower()
    for i, flag in enumerate(rule_flags):
        if flag.lower() == key:
            return i + 1
    return 0


def texts_from_rule_db(rule_db: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Return list of (name, text_for_embedding)."""
    rows: List[Tuple[str, str]] = []
    for key in ("universal_rules", "scene_specific_rules"):
        for r in rule_db.get(key, []) or []:
            name = r.get("name", "") or ""
            desc = r.get("description", "") or ""
            formula = r.get("formula", "") or ""
            text = f"{name}. {desc}"
            if formula:
                text += f" Formula: {formula}"
            rows.append((name, text.strip()))
    return rows


def build_rule_cache_for_bundle(
    bundle_dir: Path,
    out_path: Path,
    rule_flags: List[str],
    model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: str = "cpu",
    max_rules: int = 16,
) -> None:
    rule_path = bundle_dir / "rule_db.json"
    if not rule_path.is_file():
        raise FileNotFoundError(rule_path)
    rule_db = json.loads(rule_path.read_text(encoding="utf-8"))
    rows = texts_from_rule_db(rule_db)[:max_rules]
    if not rows:
        raise ValueError(f"No rules in {rule_path}")

    texts = [t for _, t in rows]
    names = [n for n, _ in rows]
    emb = encode_rule_texts(texts, model_id=model_id, device=device)
    flag_ids = torch.tensor([rule_name_to_flag_id(n, rule_flags) for n in names], dtype=torch.long)
    R = emb.shape[0]
    mask = torch.ones(R, dtype=torch.bool)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "rule_text_emb": emb,
        "rule_flag_ids": flag_ids,
        "rule_mask": mask,
        "rule_names": names,
        "bundle_dir": str(bundle_dir),
        "model_id": model_id,
    }
    torch.save(payload, out_path)
    logger.info("Wrote rule embedding cache: %s (%d rules, dim=%d)", out_path, R, emb.shape[1])
