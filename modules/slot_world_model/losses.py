"""Loss functions for SlotWorldModel training.

- ReconstructionLoss : pixel-space reconstruction (L2) for history + future frames.
- LPIPSLoss         : perceptual loss; requires the optional ``lpips`` package.
- RuleConsistencyLoss: penalizes physics-head outputs that violate the rule flags.
                      Designed to produce a first working version; differentiable via
                      soft penalties (hinge / smooth-L1 on violations).
- CombinedLoss      : bundles everything with weights from SlotWorldConfig.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SlotWorldConfig


# ---------------------------------------------------------------------------
# Pixel reconstruction
# ---------------------------------------------------------------------------


class ReconstructionLoss(nn.Module):
    def __init__(self, loss_type: str = "l2"):
        super().__init__()
        self.loss_type = loss_type

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "l2":
            return F.mse_loss(pred, gt)
        if self.loss_type == "l1":
            return F.l1_loss(pred, gt)
        raise ValueError(self.loss_type)


def _flatten_video(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 5:
        b, t, c, h, w = x.shape
        return x.reshape(b * t, c, h, w)
    return x


def foreground_mask(
    gt: torch.Tensor,
    threshold: float = 0.10,
    dilate: int = 3,
) -> torch.Tensor:
    """Approximate colored-object foreground mask from RGB colorfulness.

    CoPhy balls are high-saturation colored objects on a mostly brown/gray
    checkerboard. This mask intentionally depends only on GT images, so it is
    stable and does not reward hallucinated foreground.
    """
    flat = _flatten_video(gt)
    colorfulness = flat.max(dim=1, keepdim=True).values - flat.min(dim=1, keepdim=True).values
    mask = (colorfulness > threshold).to(flat.dtype)
    if dilate and dilate > 1:
        pad = dilate // 2
        mask = F.max_pool2d(mask, kernel_size=dilate, stride=1, padding=pad)
    if gt.dim() == 5:
        b, t, _, h, w = gt.shape
        mask = mask.reshape(b, t, 1, h, w)
    return mask


def weighted_reconstruction_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    foreground_weight: float = 5.0,
    threshold: float = 0.10,
    dilate: int = 3,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """MSE with foreground pixels up-weighted, plus diagnostic metrics."""
    fg = foreground_mask(gt, threshold=threshold, dilate=dilate)
    weight = 1.0 + (foreground_weight - 1.0) * fg
    sq = (pred - gt).pow(2)
    weighted = (sq * weight).sum() / (weight.sum() * pred.shape[-3])

    # Diagnostics: average per-pixel MSE over foreground/background separately.
    fg_c = fg.expand_as(sq)
    bg_c = 1.0 - fg_c
    fg_denom = fg_c.sum().clamp(min=1.0)
    bg_denom = bg_c.sum().clamp(min=1.0)
    fg_mse = (sq * fg_c).sum() / fg_denom
    bg_mse = (sq * bg_c).sum() / bg_denom
    mse = sq.mean()
    psnr = -10.0 * torch.log10(mse.clamp(min=1e-10))
    metrics = {
        "mse": mse,
        "weighted_mse": weighted,
        "fg_mse": fg_mse,
        "bg_mse": bg_mse,
        "fg_fraction": fg.mean(),
        "psnr": psnr,
    }
    return weighted, metrics


# ---------------------------------------------------------------------------
# LPIPS (lazy import — optional dependency)
# ---------------------------------------------------------------------------


class LPIPSLoss(nn.Module):
    def __init__(self, net: str = "vgg"):
        super().__init__()
        try:
            import lpips                                # type: ignore
            self.model = lpips.LPIPS(net=net, verbose=False)
            for p in self.model.parameters():
                p.requires_grad = False
            self.enabled = True
        except ImportError:
            self.model = None
            self.enabled = False

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        if not self.enabled or self.model is None:
            return pred.new_zeros(())
        # expects images in [-1, 1], shape [B, 3, H, W]; we receive [B, T, 3, H, W] or [B, 3, H, W]
        if pred.dim() == 5:
            B, T, C, H, W = pred.shape
            pred = pred.reshape(B * T, C, H, W)
            gt = gt.reshape(B * T, C, H, W)
        return self.model(pred * 2 - 1, gt * 2 - 1).mean()


# ---------------------------------------------------------------------------
# Rule consistency
# ---------------------------------------------------------------------------


@dataclass
class RuleConsistencyConfig:
    world_min: float = 0.0
    world_max: float = 1.0
    boundary_margin: float = 0.02         # soft margin before penalty kicks in
    friction_upper_bound: float = 1.02    # v_t should not grow significantly frame-to-frame without input


class RuleConsistencyLoss(nn.Module):
    """Penalizes violations of canonical physics rules on the model's physics-head output.

    Expects ``phys`` from SlotWorldModel.forward: [B, T_future, K, 4] with channels
    (x, y, vx, vy) in normalized coords.

    Rule flags supported:
      - boundary_reflection : positions must stay in [0, 1] (soft-hinge)
      - friction_decay      : |v_{t+1}| ≤ friction_upper_bound · |v_t| + ε
      - stationary_requires_force : slots with no neighbour in contact shouldn't
                                    accelerate (approximated as |Δv| small)
      - elastic_collision   : currently unsupervised placeholder (zero loss)
      - heavy_deflect_less  : relative velocity change for heavier object
                              should be smaller; needs attribute context.
    """

    def __init__(self, cfg: SlotWorldConfig,
                 rc_cfg: Optional[RuleConsistencyConfig] = None):
        super().__init__()
        self.cfg = cfg
        self.rc_cfg = rc_cfg or RuleConsistencyConfig()
        self.flag_names = cfg.rule_flags
        self.flag_to_idx = {n: i + 1 for i, n in enumerate(self.flag_names)}

    def _active_mask(
        self,
        rule_flag_ids: Optional[torch.Tensor],
        name: str,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """True if the batch element has ``name`` among its active flags."""
        if rule_flag_ids is None:
            return torch.ones(batch_size, dtype=torch.bool, device=device)
        idx = self.flag_to_idx.get(name, -1)
        if idx < 0:
            return torch.zeros(rule_flag_ids.size(0), dtype=torch.bool,
                               device=rule_flag_ids.device)
        return (rule_flag_ids == idx).any(dim=1)

    def forward(
        self,
        phys: torch.Tensor,                              # [B, T_future, K, 4]
        rule_flag_ids: Optional[torch.Tensor] = None,
        attr_per_slot: Optional[torch.Tensor] = None,    # [B, K, attr_dim] (unused in v1)
    ) -> Dict[str, torch.Tensor]:
        B, T, K, _ = phys.shape
        pos = phys[..., :2]                              # [B, T, K, 2]
        vel = phys[..., 2:]                              # [B, T, K, 2]
        device = phys.device
        out: Dict[str, torch.Tensor] = {}
        total = phys.new_zeros(())

        # ── Boundary: soft hinge on positions outside [margin, 1-margin] ──
        m = self.rc_cfg.boundary_margin
        lower = torch.relu(m - pos)
        upper = torch.relu(pos - (self.rc_cfg.world_max - m))
        b_pen = (lower.pow(2) + upper.pow(2)).mean(dim=(1, 2, 3))            # [B]
        if rule_flag_ids is not None:
            act = self._active_mask(rule_flag_ids, "boundary_reflection", B, device).float()
            b_pen = b_pen * act
        out["rc_boundary"] = b_pen.mean()
        total = total + out["rc_boundary"]

        # ── Friction decay: |v_{t+1}| ≤ f · |v_t| ─────────────────────────
        if T >= 2:
            v_mag = vel.norm(dim=-1)                                          # [B, T, K]
            prev = v_mag[:, :-1]
            nxt = v_mag[:, 1:]
            growth = torch.relu(nxt - self.rc_cfg.friction_upper_bound * prev)
            f_pen = growth.pow(2).mean(dim=(1, 2))                            # [B]
            if rule_flag_ids is not None:
                act = self._active_mask(rule_flag_ids, "friction_decay", B, device).float()
                f_pen = f_pen * act
            out["rc_friction"] = f_pen.mean()
            total = total + out["rc_friction"]

        # ── Stationary requires force (very loose proxy) ──────────────────
        if T >= 2:
            prev_v = vel[:, :-1]
            dv = vel[:, 1:] - prev_v
            # if |v_prev| ~ 0, then dv should also be small (no sudden motion)
            low_prev = torch.exp(-prev_v.norm(dim=-1) * 20.0)                 # [B, T-1, K]
            sp_pen = (dv.norm(dim=-1) * low_prev).pow(2).mean(dim=(1, 2))     # [B]
            if rule_flag_ids is not None:
                act = self._active_mask(rule_flag_ids, "stationary_requires_force", B, device).float()
                sp_pen = sp_pen * act
            out["rc_stationary"] = sp_pen.mean()
            total = total + out["rc_stationary"]

        out["rc_total"] = total
        return out


# ---------------------------------------------------------------------------
# Combined loss (bundles everything)
# ---------------------------------------------------------------------------


class CombinedLoss(nn.Module):
    def __init__(self, cfg: SlotWorldConfig):
        super().__init__()
        self.cfg = cfg
        self.recon = ReconstructionLoss(loss_type="l2")
        self._lpips: Optional[LPIPSLoss] = None  # lazy: constructing LPIPS downloads VGG weights
        self.rule_consistency = RuleConsistencyLoss(cfg)

    def forward(
        self,
        model_out: Dict[str, torch.Tensor],
        targets: Dict[str, Optional[torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        cfg = self.cfg
        logs: Dict[str, torch.Tensor] = {}
        total = model_out["recon_future"].new_zeros(())

        # ── pixel reconstruction on predicted future ─────────────────────
        l_rec, fut_m = weighted_reconstruction_loss(
            model_out["recon_future"],
            model_out["video_future"],
            foreground_weight=cfg.foreground_weight,
            threshold=cfg.foreground_threshold,
            dilate=cfg.foreground_dilate,
        )
        l_rec_hist, hist_m = weighted_reconstruction_loss(
            model_out["recon_hist"],
            model_out["video_hist"],
            foreground_weight=cfg.foreground_weight,
            threshold=cfg.foreground_threshold,
            dilate=cfg.foreground_dilate,
        )
        logs["recon_future"] = fut_m["mse"]
        logs["recon_future_weighted"] = l_rec
        logs["recon_future_fg"] = fut_m["fg_mse"]
        logs["recon_future_bg"] = fut_m["bg_mse"]
        logs["recon_future_fg_frac"] = fut_m["fg_fraction"]
        logs["recon_future_psnr"] = fut_m["psnr"]
        logs["recon_hist"] = hist_m["mse"]
        logs["recon_hist_weighted"] = l_rec_hist
        logs["recon_hist_fg"] = hist_m["fg_mse"]
        logs["recon_hist_bg"] = hist_m["bg_mse"]
        logs["recon_hist_psnr"] = hist_m["psnr"]
        total = total + cfg.w_recon * (l_rec + 0.5 * l_rec_hist)

        # ── LPIPS perceptual ────────────────────────────────────────────
        if cfg.w_lpips > 0:
            if self._lpips is None:
                self._lpips = LPIPSLoss()
            if self._lpips.enabled:
                l_lp = self._lpips(model_out["recon_future"], model_out["video_future"])
                logs["lpips"] = l_lp
                total = total + cfg.w_lpips * l_lp

        # ── Aligner probe CE (needs observation slots + GT colors) ──────
        slots_hist = model_out["slots_all"][:, :cfg.num_observation_frames]
        slot2obj = model_out["slot2obj"]
        obj_color = targets["obj_color"]
        if obj_color is not None and cfg.w_color_probe > 0:
            # NOTE: aligner is under `model.aligner`; callers pass it via targets['aligner']
            aligner = targets.get("aligner", None)
            if aligner is not None:
                l_probe = aligner.probe_loss(slots_hist, slot2obj, obj_color)
                logs["color_probe"] = l_probe
                with torch.no_grad():
                    valid = slot2obj >= 0
                    if valid.any():
                        target = obj_color.gather(1, slot2obj.clamp(min=0))
                        logits = aligner.color_logits(slots_hist.mean(dim=1))
                        pred = logits.argmax(dim=-1)
                        acc = ((pred == target) & valid).sum().float() / valid.sum().float().clamp(min=1.0)
                    else:
                        acc = l_probe.new_zeros(())
                    logs["color_probe_acc"] = acc
                total = total + cfg.w_color_probe * l_probe

        # ── Optional GT position loss (CoPhy / CLEVRER both have this) ──
        if cfg.w_position > 0 and targets.get("gt_positions_future") is not None:
            gt_pos = targets["gt_positions_future"]                # [B, T_f, N, 2] normalized
            slot2obj = model_out["slot2obj"]                       # [B, K]
            pred_xy = model_out["phys"][..., :2]                   # [B, T_f, K, 2]
            # gather GT per slot by slot2obj
            B, T_f, K, _ = pred_xy.shape
            idx = slot2obj.clamp(min=0)
            gt_per_slot = gt_pos.gather(
                2, idx.view(B, 1, K, 1).expand(B, T_f, K, 2),
            )
            valid = (slot2obj >= 0).view(B, 1, K, 1).expand_as(pred_xy)
            l_pos = ((pred_xy - gt_per_slot) * valid).pow(2).mean()
            logs["position"] = l_pos
            total = total + cfg.w_position * l_pos

        # ── Rule consistency ────────────────────────────────────────────
        if cfg.w_rule_consistency > 0:
            rc = self.rule_consistency(
                model_out["phys"],
                rule_flag_ids=targets.get("rule_flag_ids"),
                attr_per_slot=model_out.get("attr_per_slot"),
            )
            logs.update(rc)
            total = total + cfg.w_rule_consistency * rc["rc_total"]

        logs["loss"] = total
        return logs
