"""Small SlotWorldModel smoke / overfit test on 2–3 CoPhy videos (real frames + M1/M2/M3 JSON).

Steps performed:
  1) Ensure ``savi_bootstrap.pt`` exists (``init_savi_encoder_ckpt.py``).
  2) Build rule embedding caches under ``--rule-cache-dir`` if missing.
  3) Run a few optimizer steps (recon + color probe; LPIPS & rule consistency off by default).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from modules.slot_world_model import CombinedLoss, SlotWorldConfig, SlotWorldModel
from modules.slot_world_model.cophy_dataset import CophySlotWorldDataset, collate_slot_batch
from modules.slot_world_model.rule_text_cache import build_rule_cache_for_bundle


def _to_device(obj, device: torch.device):
    """Recursively move tensors in nested dict/list structures to device."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_device(v, device) for v in obj)
    return obj


def default_three_video_manifest(project: Path) -> list[dict[str, str]]:
    """342_72 / 342_200 share baseline run; 342_88 from quick_test (has scene_graphs)."""
    baseline = project / "outputs/baseline_cophy_20260414_025859"
    quick = project / "outputs/quick_test_plan_render_20260416_102631"
    return [
        {
            "video_key": "342_72",
            "bundle_dir": str(baseline / "cophy_ballsCF_342_72"),
            "rule_cache_key": "cophy_ballsCF_342_72",
        },
        {
            "video_key": "342_200",
            "bundle_dir": str(baseline / "cophy_ballsCF_342_200"),
            "rule_cache_key": "cophy_ballsCF_342_200",
        },
        {
            "video_key": "342_88",
            "bundle_dir": str(quick / "cophy_ballsCF_342_88"),
            "rule_cache_key": "cophy_ballsCF_342_88",
        },
    ]


def ensure_rule_caches(entries: list[dict], cache_dir: Path, device: str, cfg: SlotWorldConfig) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for e in entries:
        key = e.get("rule_cache_key") or f"cophy_ballsCF_{e['video_key']}"
        out = cache_dir / f"{key}.pt"
        if out.is_file():
            continue
        print(f"[cache] building {out}")
        build_rule_cache_for_bundle(
            Path(e["bundle_dir"]),
            out,
            rule_flags=list(cfg.rule_flags),
            device=device,
        )


def ensure_savi_ckpt(path: Path, image_size: int, num_slots: int, slot_dim: int) -> None:
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    from modules.slot_world_model.slot_backbone import SlotAttentionEncoder

    enc = SlotAttentionEncoder(
        image_size=image_size,
        num_slots=num_slots,
        slot_dim=slot_dim,
        hidden=64,
        iters=3,
        num_channels=3,
    )
    torch.save({"slot_encoder": enc.state_dict()}, path)
    print(f"[savi] wrote bootstrap encoder to {path}")


def _save_recon_preview(model_out: dict, out_dir: Path, step: int) -> None:
    """Save GT future frames and predicted future frames in one small grid."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        gt = model_out["video_future"][0].detach().cpu().clamp(0, 1)
        pred = model_out["recon_future"][0].detach().cpu().clamp(0, 1)
        # Row 1: GT future, Row 2: predicted future.
        grid = torch.cat([gt, pred], dim=0)
        save_image(grid, out_dir / f"recon_step_{step:06d}.png", nrow=gt.shape[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", type=str, default=str(_ROOT))
    ap.add_argument(
        "--manifest",
        type=str,
        default="",
        help="JSON file: list of {video_key, bundle_dir, rule_cache_key} (overrides --num-videos default list)",
    )
    ap.add_argument("--cophy-root", type=str, default=str(_ROOT / "data/processed/cophy"))
    ap.add_argument("--rule-cache-dir", type=str, default=str(_ROOT / "outputs/slot_world_cache/rule_emb"))
    ap.add_argument("--savi-ckpt", type=str, default=str(_ROOT / "checkpoints/slot_world/savi_bootstrap.pt"))
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--foreground-weight", type=float, default=5.0)
    ap.add_argument("--foreground-threshold", type=float, default=0.10)
    ap.add_argument("--foreground-dilate", type=int, default=3)
    ap.add_argument("--unfreeze-savi-encoder", action="store_true",
                    help="Train the slot encoder too. Use this when using the bootstrap/random encoder.")
    ap.add_argument("--save-every", type=int, default=0,
                    help="If >0, save reconstruction previews every N steps.")
    ap.add_argument("--ckpt-every", type=int, default=0,
                    help="If >0, save checkpoints every N steps.")
    ap.add_argument("--output-dir", type=str, default="",
                    help="Persistent output directory for checkpoints and recon previews.")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--encode-device", type=str, default=None,
                    help="Device for rule text encoding when building caches (defaults to --device)")
    ap.add_argument("--num-videos", type=int, default=3, choices=(1, 2, 3))
    args = ap.parse_args()

    project = Path(args.project_dir)
    encode_dev = args.encode_device or args.device

    print("[boot] cwd=", Path.cwd(), "project=", project, flush=True)

    cfg = SlotWorldConfig()
    cfg.image_size = 64
    cfg.num_observation_frames = 4
    cfg.num_rollout_frames = 3
    cfg.num_train_steps = args.steps
    cfg.w_rule_consistency = 0.0
    cfg.w_lpips = 0.0
    cfg.w_position = 0.0
    cfg.w_color_probe = 0.2
    cfg.d_model = 96
    cfg.slot_dim = 96
    cfg.encoder_hidden = 64
    cfg.decoder_hidden = 64
    cfg.num_heads = 4
    cfg.num_layers = 2
    cfg.text_encoder_dim = 384
    cfg.savi_encoder_ckpt = args.savi_ckpt
    cfg.freeze_savi_encoder = not args.unfreeze_savi_encoder
    cfg.foreground_weight = args.foreground_weight
    cfg.foreground_threshold = args.foreground_threshold
    cfg.foreground_dilate = args.foreground_dilate
    cfg.resolve()

    savi_path = Path(args.savi_ckpt)
    ensure_savi_ckpt(savi_path, cfg.image_size, cfg.num_slots, cfg.slot_dim)

    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        if not isinstance(manifest, list) or not manifest:
            raise ValueError("--manifest must be a non-empty JSON list")
        print("[boot] manifest entries=", len(manifest), flush=True)
    else:
        manifest = default_three_video_manifest(project)[: args.num_videos]
    cfg.batch_size = min(args.batch_size, len(manifest))
    ensure_rule_caches(manifest, Path(args.rule_cache_dir), encode_dev, cfg)

    print(
        "[boot] cophy_root=", args.cophy_root,
        "rule_cache_dir=", args.rule_cache_dir,
        "savi_ckpt=", args.savi_ckpt,
        "freeze_savi_encoder=", cfg.freeze_savi_encoder,
        "fg_weight=", cfg.foreground_weight,
        "fg_threshold=", cfg.foreground_threshold,
        flush=True,
    )

    ds = CophySlotWorldDataset(
        cfg,
        cophy_root=Path(args.cophy_root),
        entries=manifest,
        rule_emb_cache_dir=Path(args.rule_cache_dir),
    )
    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_slot_batch,
        drop_last=(len(ds) >= cfg.batch_size),
    )

    device = torch.device(args.device)
    print("[boot] device=", device, "encode_device=", encode_dev, flush=True)
    model = SlotWorldModel(cfg).to(device)
    loss_fn = CombinedLoss(cfg).to(device)
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=cfg.weight_decay,
    )
    output_dir = Path(args.output_dir) if args.output_dir else None
    if output_dir is not None:
        (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (output_dir / "recon").mkdir(parents=True, exist_ok=True)
        print("[boot] output_dir=", output_dir, flush=True)

    step = 0
    while step < args.steps:
        for batch in loader:
            batch = _to_device(batch, device)
            if step == 0:
                print(
                    "[debug] first batch devices:",
                    "video=", batch["video"].device,
                    "attrs.color=", batch["attrs"]["color"].device,
                    "edges.rel_type=", batch["edges"]["rel_type"].device,
                    "rule_text_emb=", batch["rule_text_emb"].device,
                    flush=True,
                )
            optim.zero_grad(set_to_none=True)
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
                "gt_positions_future": None,
            }
            logs = loss_fn(out, targets)
            logs["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
            optim.step()
            if step % args.log_every == 0:
                print(
                    f"step={step} loss={logs['loss'].item():.4f} "
                    f"recon_f={logs['recon_future'].item():.4f} "
                    f"fg={logs['recon_future_fg'].item():.4f} "
                    f"bg={logs['recon_future_bg'].item():.4f} "
                    f"psnr={logs['recon_future_psnr'].item():.2f} "
                    f"probe={logs.get('color_probe', torch.tensor(0)).item():.4f} "
                    f"probe_acc={logs.get('color_probe_acc', torch.tensor(0)).item():.3f}",
                    flush=True,
                )
            if output_dir is not None and args.save_every > 0 and step % args.save_every == 0:
                _save_recon_preview(out, output_dir / "recon", step)
            if output_dir is not None and args.ckpt_every > 0 and step > 0 and step % args.ckpt_every == 0:
                ckpt = output_dir / "checkpoints" / f"step_{step:06d}.pt"
                torch.save({
                    "step": step,
                    "model": model.state_dict(),
                    "optim": optim.state_dict(),
                    "cfg": vars(cfg),
                }, ckpt)
                print("[save] checkpoint=", ckpt, flush=True)
            step += 1
            if step >= args.steps:
                break

    if output_dir is not None:
        final_ckpt = output_dir / "checkpoints" / "final.pt"
        torch.save({
            "step": step,
            "model": model.state_dict(),
            "optim": optim.state_dict(),
            "cfg": vars(cfg),
        }, final_ckpt)
        print("[save] final checkpoint=", final_ckpt, flush=True)
    print("Small test finished OK.", flush=True)


if __name__ == "__main__":
    main()
