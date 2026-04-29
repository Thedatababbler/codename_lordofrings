"""Training entry point for SlotWorldModel.

This script wires the model + losses together. The *data* pipeline is
intentionally left modular so you can plug in:
  - CoPhy / CLEVRER videos (via the existing dataset loaders)
  - M1 attribute JSONs (attribute_db)
  - M2 rule flags + text embeddings (rule_db)
  - M3 scene graphs (relation tensors)

A ``SlotWorldDataset`` skeleton is included; adapt ``__getitem__`` to read
your actual cached files. For a quick smoke test of the model itself, run
``python scripts/train_slot_world_model.py --dry-run``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Make modules package importable when running as script
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from modules.slot_world_model import (    # noqa: E402
    CombinedLoss,
    SlotWorldConfig,
    SlotWorldModel,
)


# ---------------------------------------------------------------------------
# Dataset skeleton
# ---------------------------------------------------------------------------


class DummySlotWorldDataset(Dataset):
    """Generates random tensors with the correct shapes — for smoke tests."""

    def __init__(self, cfg: SlotWorldConfig, length: int = 64,
                 num_objects: int = 4, num_rules: int = 4):
        self.cfg = cfg
        self.length = length
        self.num_objects = num_objects
        self.num_rules = num_rules

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        cfg = self.cfg
        T_total = cfg.num_observation_frames + cfg.num_rollout_frames
        N = self.num_objects
        video = torch.rand(T_total, cfg.num_channels, cfg.image_size, cfg.image_size)

        attrs = {
            "color": torch.randint(1, cfg.num_colors + 1, (N,)),
            "material": torch.randint(1, cfg.num_materials + 1, (N,)),
            "shape": torch.randint(1, cfg.num_shapes + 1, (N,)),
            "mass": torch.randint(1, cfg.mass_buckets + 1, (N,)),
            "size": torch.randint(1, cfg.size_buckets + 1, (N,)),
            "scalars": torch.rand(N, 2),
            "mask": torch.ones(N, dtype=torch.bool),
        }

        edges = {
            "rel_type": torch.randint(0, cfg.num_relation_types + 1, (T_total, N, N)),
            "dist_bucket": torch.randint(0, cfg.num_distance_buckets + 1, (T_total, N, N)),
            "ttc_bucket": torch.randint(0, cfg.num_ttc_buckets + 1, (T_total, N, N)),
            "mass_ratio": torch.rand(T_total, N, N),
            "same_mat": (torch.rand(T_total, N, N) > 0.5).float(),
        }

        rule_flag_ids = torch.randint(1, len(cfg.rule_flags) + 1, (self.num_rules,))
        rule_mask = torch.ones(self.num_rules, dtype=torch.bool)
        rule_text_emb = torch.randn(self.num_rules, cfg.text_encoder_dim)

        return {
            "video": video,
            "attrs": attrs,
            "edges": edges,
            "rule_flag_ids": rule_flag_ids,
            "rule_mask": rule_mask,
            "rule_text_emb": rule_text_emb,
        }


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------


def _stack_dict(items: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    keys = items[0].keys()
    return {k: torch.stack([it[k] for it in items], dim=0) for k in keys}


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "video": torch.stack([b["video"] for b in batch], dim=0),
        "attrs": _stack_dict([b["attrs"] for b in batch]),
        "edges": _stack_dict([b["edges"] for b in batch]),
        "rule_flag_ids": torch.stack([b["rule_flag_ids"] for b in batch], dim=0),
        "rule_mask": torch.stack([b["rule_mask"] for b in batch], dim=0),
        "rule_text_emb": torch.stack([b["rule_text_emb"] for b in batch], dim=0),
    }
    return out


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def cosine_lr(step: int, max_step: int, base_lr: float, warmup: int = 0) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    import math
    p = (step - warmup) / max(1, (max_step - warmup))
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * p))


def train(cfg: SlotWorldConfig, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)

    model = SlotWorldModel(cfg).to(device)
    loss_fn = CombinedLoss(cfg).to(device)

    dataset = DummySlotWorldDataset(cfg) if args.dry_run else _build_real_dataset(cfg, args)
    loader = DataLoader(dataset, batch_size=cfg.batch_size,
                        shuffle=(not args.dry_run),
                        collate_fn=collate_fn,
                        num_workers=args.num_workers, drop_last=True)

    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                              weight_decay=cfg.weight_decay)

    step = 0
    if args.resume and Path(args.resume).exists():
        sd = torch.load(args.resume, map_location=device)
        model.load_state_dict(sd["model"]); optim.load_state_dict(sd["optim"])
        step = sd.get("step", 0)
        print(f"[resume] from step={step}")

    ckpt_dir = Path(args.ckpt_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "train.log"
    log_f = log_path.open("a")

    while step < cfg.num_train_steps:
        for batch in loader:
            batch = _to_device(batch, device)
            model.train()

            out = model(
                video=batch["video"],
                object_attrs=batch["attrs"],
                edge_inputs=batch["edges"],
                rule_flag_ids=batch["rule_flag_ids"],
                rule_text_emb=batch["rule_text_emb"],
                rule_mask=batch["rule_mask"],
            )

            targets = {
                "obj_color": batch["attrs"]["color"],
                "aligner": model.aligner,
                "rule_flag_ids": batch["rule_flag_ids"],
                "gt_positions_future": batch.get("gt_positions_future"),
            }

            logs = loss_fn(out, targets)
            loss = logs["loss"]

            lr = cosine_lr(step, cfg.num_train_steps, cfg.lr, cfg.warmup_steps)
            for g in optim.param_groups:
                g["lr"] = lr
            optim.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
            optim.step()

            if step % args.log_every == 0:
                msg = (f"step={step} lr={lr:.2e} "
                       + " ".join(f"{k}={v.item():.4f}" for k, v in logs.items()
                                  if isinstance(v, torch.Tensor) and v.ndim == 0))
                print(msg); log_f.write(msg + "\n"); log_f.flush()

            if step > 0 and step % args.ckpt_every == 0:
                ckpt = ckpt_dir / f"step_{step:08d}.pt"
                torch.save({"model": model.state_dict(), "optim": optim.state_dict(),
                            "step": step, "cfg": vars(cfg)}, ckpt)
                print(f"[ckpt] saved {ckpt}")

            step += 1
            if step >= cfg.num_train_steps:
                break

    log_f.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_device(batch: Any, device: torch.device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {k: _to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        t = type(batch)
        return t(_to_device(v, device) for v in batch)
    return batch


def _build_real_dataset(cfg: SlotWorldConfig, args) -> Dataset:
    """TODO: implement the real dataset that reads:
          - video from /mnt/rds/.../cophy_processed/ (or clevrer)
          - M1 attribute_db JSON  (scripts/preprocess_*.py outputs)
          - M2 rule_db / rule_text_embeddings
          - M3 scene_graph JSON  (scene_graphs directory)
    and returns the same dict shape as DummySlotWorldDataset.__getitem__.
    """
    raise NotImplementedError(
        "Plug the real dataset in; use DummySlotWorldDataset as a schema reference."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None,
                        help="Optional YAML or JSON file overriding SlotWorldConfig fields")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/slot_world_model")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--ckpt-every", type=int, default=2000)
    parser.add_argument("--dry-run", action="store_true",
                        help="Use dummy dataset and a tiny step budget to verify the pipeline.")
    args = parser.parse_args()

    cfg = SlotWorldConfig()
    if args.config:
        path = Path(args.config)
        if path.suffix in {".yml", ".yaml"}:
            import yaml  # type: ignore
            overrides = yaml.safe_load(path.read_text())
        else:
            overrides = json.loads(path.read_text())
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    cfg.resolve()

    if args.dry_run:
        cfg.num_train_steps = 20
        cfg.batch_size = 2
        cfg.image_size = 64

    print("Config:", cfg)
    train(cfg, args)


if __name__ == "__main__":
    main()
