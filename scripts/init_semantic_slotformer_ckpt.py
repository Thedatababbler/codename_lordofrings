"""Initialize SemanticSlotFormer from an official SlotFormer checkpoint.

This keeps all original SlotFormer weights that still match by name/shape and
leaves the new semantic adapters at their zero-initialized values.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import torch


def _load_params(params_path: Path):
    spec = importlib.util.spec_from_file_location("semantic_params", params_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.SlotFormerParams()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--params", required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    source_root = Path(args.source_root).resolve()
    sys.path.insert(0, str(source_root))
    os.chdir(source_root)

    from slotformer.video_prediction.models import build_model

    params = _load_params(Path(args.params).resolve())
    model = build_model(params)
    model_sd = model.state_dict()

    ckpt = torch.load(args.pretrained, map_location="cpu")
    pretrained_sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    matched = {
        key: val
        for key, val in pretrained_sd.items()
        if key in model_sd and model_sd[key].shape == val.shape
    }
    model_sd.update(matched)
    model.load_state_dict(model_sd)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "matched_keys": sorted(matched.keys()),
            "source_checkpoint": str(Path(args.pretrained).resolve()),
        },
        out,
    )
    print(
        f"Saved {out} with {len(matched)}/{len(pretrained_sd)} "
        "pretrained SlotFormer keys matched."
    )


if __name__ == "__main__":
    main()
