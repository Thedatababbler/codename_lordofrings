"""Load weights into our SlotAttentionEncoder from a PyTorch checkpoint.

Official Google SAVi is JAX; community PyTorch ports vary in key naming.
This loader strips common prefixes and applies ``strict=False`` so partial
matches still run (useful when only the CNN+slot blocks overlap).

Typical workflow:
  1) ``python scripts/init_savi_encoder_ckpt.py --out checkpoints/slot_world/savi_bootstrap.pt``
     → saves *this repo's* encoder init (architecture-matched bootstrap).
  2) Replace the file with your own PyTorch SAVi / SlotFormer encoder weights
     that share the same submodule names (``cnn.*``, ``pos_emb.*``, ``mlp.*``,
     ``slot_attn.*``) — or expect partial load + fine-tune.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

_PREFIXES = ("module.", "model.", "encoder.", "slot_encoder.", "slot_enc.")


def _unwrap_checkpoint(blob: Any) -> Dict[str, torch.Tensor]:
    if isinstance(blob, dict):
        for k in ("slot_encoder", "encoder", "model", "state_dict", "net"):
            if k in blob and isinstance(blob[k], dict):
                inner = blob[k]
                if inner and isinstance(next(iter(inner.values())), torch.Tensor):
                    return inner
        if blob and isinstance(next(iter(blob.values())), torch.Tensor):
            return blob
    raise ValueError(f"Unrecognized checkpoint format: {type(blob)}")


def _strip_prefixes(key: str) -> str:
    k = key
    changed = True
    while changed:
        changed = False
        for p in _PREFIXES:
            if k.startswith(p):
                k = k[len(p):]
                changed = True
    return k


def load_slot_encoder_state_dict(
    encoder: nn.Module,
    ckpt_path: str | Path,
    strict: bool = False,
) -> Tuple[int, int, list[str]]:
    """Load ``ckpt_path`` into ``encoder`` (in-place).

    Returns:
        (num_keys_in_ckpt, num_matched_keys, missing_keys)
    """
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    blob = torch.load(path, map_location="cpu", weights_only=False)
    raw_sd = _unwrap_checkpoint(blob)
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        nk = _strip_prefixes(k)
        cleaned[nk] = v

    enc_sd = encoder.state_dict()
    matched = 0
    load_sd: Dict[str, torch.Tensor] = {}
    for k, v in cleaned.items():
        if k in enc_sd and enc_sd[k].shape == v.shape:
            load_sd[k] = v
            matched += 1
        elif k in enc_sd:
            logger.warning("SAVi ckpt skip shape mismatch: %s ckpt=%s model=%s", k, tuple(v.shape), tuple(enc_sd[k].shape))

    missing, unexpected = encoder.load_state_dict(load_sd, strict=False)
    logger.info(
        "Loaded SAVi-compatible encoder from %s: %d/%d keys matched; missing=%d unexpected=%d",
        path, matched, len(cleaned), len(missing), len(unexpected),
    )
    return len(cleaned), matched, list(missing)


def freeze_module(module: nn.Module, freeze: bool = True) -> None:
    for p in module.parameters():
        p.requires_grad = not freeze
