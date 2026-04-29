"""Pre-compute rule text embeddings from ``rule_db.json`` (M2 output)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from modules.slot_world_model.config import SlotWorldConfig
from modules.slot_world_model.rule_text_cache import build_rule_cache_for_bundle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=str, required=True, help="Directory containing rule_db.json")
    ap.add_argument("--out", type=str, required=True, help="Output .pt path")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--model-id", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--max-rules", type=int, default=16)
    args = ap.parse_args()

    cfg = SlotWorldConfig().resolve()
    build_rule_cache_for_bundle(
        Path(args.bundle),
        Path(args.out),
        rule_flags=list(cfg.rule_flags),
        model_id=args.model_id,
        device=args.device,
        max_rules=args.max_rules,
    )
    print("Done:", args.out)


if __name__ == "__main__":
    main()
