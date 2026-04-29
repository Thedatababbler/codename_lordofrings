"""Export SlotAttentionEncoder weights (SAVi-S–style CNN + slot attention) to a .pt file.

This is **architecture-compatible** with ``SlotWorldModel.slot_enc`` — not the
official JAX SAVi checkpoint. Use it as a reproducible bootstrap; replace the
file with your own PyTorch SAVi weights if keys overlap.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from modules.slot_world_model import SlotWorldConfig
from modules.slot_world_model.slot_backbone import SlotAttentionEncoder
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default="checkpoints/slot_world/savi_bootstrap.pt")
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--num-slots", type=int, default=6)
    p.add_argument("--slot-dim", type=int, default=192)
    p.add_argument("--encoder-hidden", type=int, default=64)
    args = p.parse_args()

    cfg = SlotWorldConfig(
        image_size=args.image_size,
        num_slots=args.num_slots,
        slot_dim=args.slot_dim,
        encoder_hidden=args.encoder_hidden,
    )
    enc = SlotAttentionEncoder(
        image_size=cfg.image_size,
        num_slots=cfg.num_slots,
        slot_dim=cfg.slot_dim,
        hidden=cfg.encoder_hidden,
        iters=cfg.slot_iters,
        num_channels=cfg.num_channels,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"slot_encoder": enc.state_dict(), "meta": vars(cfg)}, out)
    print(f"Wrote {out} ({sum(t.numel() for t in enc.parameters())} params)")


if __name__ == "__main__":
    main()
