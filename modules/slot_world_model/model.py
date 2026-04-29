"""SlotWorldModel — glues together:
  Slot encoder → Attribute+Rule+Edge conditioning → Dynamics rollout → Decoder

Inputs for one batch:
  video        : [B, T_total, C, H, W]   (first T_obs = history, rest = targets)
  object_attrs : dict with color/material/shape/mass/size (long) + scalars (float)
                 each [B, N]; plus 'mask' [B, N] and 'color' target shared
  rule_flag_ids: [B, R] long (0 = PAD) — canonical rule flags from M2
  rule_text_emb: Optional[ [B, R, D_text] ] pre-computed text embeddings
  rule_mask    : [B, R] bool
  edge_inputs  : dict per frame (rel_type/dist_bucket/ttc_bucket [B, T, N, N] long;
                 mass_ratio/same_mat [B, T, N, N] float)
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .aligner import SlotObjectAligner
from .config import SlotWorldConfig
from .dynamics import SlotDynamicsStack
from .encoders import AttributeEncoder, RuleEncoder, EdgeEncoder
from .savi_ckpt import freeze_module, load_slot_encoder_state_dict
from .slot_backbone import SlotAttentionEncoder, SpatialBroadcastDecoder


class SlotWorldModel(nn.Module):
    def __init__(self, cfg: SlotWorldConfig):
        super().__init__()
        cfg.resolve()
        self.cfg = cfg

        # Backbone
        self.slot_enc = SlotAttentionEncoder(
            image_size=cfg.image_size,
            num_slots=cfg.num_slots,
            slot_dim=cfg.slot_dim,
            hidden=cfg.encoder_hidden,
            iters=cfg.slot_iters,
            num_channels=cfg.num_channels,
        )
        if getattr(cfg, "savi_encoder_ckpt", ""):
            load_slot_encoder_state_dict(self.slot_enc, cfg.savi_encoder_ckpt, strict=False)
        if getattr(cfg, "freeze_savi_encoder", False):
            freeze_module(self.slot_enc, True)
        self.decoder = SpatialBroadcastDecoder(
            image_size=cfg.image_size,
            slot_dim=cfg.slot_dim,
            hidden=cfg.decoder_hidden,
            num_channels=cfg.num_channels,
        )

        # Conditioning encoders
        self.attr_enc = AttributeEncoder(cfg)
        self.rule_enc = RuleEncoder(cfg)
        self.edge_enc = EdgeEncoder(cfg)

        # Slot ↔ object alignment
        self.aligner = SlotObjectAligner(cfg)

        # Attribute injection: project concat(slot, attr) back to d_model
        self.slot_proj_in = nn.Linear(cfg.slot_dim, cfg.d_model)
        self.attr_proj = nn.Linear(cfg.attr_dim, cfg.d_model)

        # Dynamics
        self.dynamics = SlotDynamicsStack(
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_layers,
            rule_dim=cfg.rule_dim,
            edge_feat_dim=cfg.edge_feat_dim,
            ffn_mult=cfg.ffn_mult,
            dropout=cfg.dropout,
        )
        self.slot_proj_out = nn.Linear(cfg.d_model, cfg.slot_dim)

        # Learnable positional encodings
        self.time_emb = nn.Parameter(torch.zeros(1, cfg.num_observation_frames
                                                 + cfg.num_rollout_frames, 1, cfg.d_model))
        self.slot_emb = nn.Parameter(torch.zeros(1, 1, cfg.num_slots, cfg.d_model))
        nn.init.normal_(self.time_emb, std=0.02)
        nn.init.normal_(self.slot_emb, std=0.02)

        # Predictor head for rule-consistency (optional): reads each slot after dynamics
        # and produces (x, y, vx, vy) in normalized coords for a physical-plausibility check.
        self.phys_head = nn.Sequential(
            nn.Linear(cfg.slot_dim, cfg.slot_dim),
            nn.GELU(),
            nn.Linear(cfg.slot_dim, 4),  # (x, y, vx, vy)
        )

    # ────────────────────────────────────────────────────────────────
    # Conditioning prep
    # ────────────────────────────────────────────────────────────────

    def _prepare_rules(self, rule_flag_ids, rule_text_emb, rule_mask):
        tokens, rule_global = self.rule_enc(
            flag_ids=rule_flag_ids,
            text_emb=rule_text_emb,
            token_mask=rule_mask,
        )
        kpm = ~rule_mask if rule_mask is not None else None
        return tokens, rule_global, kpm

    def _prepare_attr_per_slot(self, slot2obj: torch.Tensor,
                               obj_attr_feat: torch.Tensor) -> torch.Tensor:
        return self.aligner.slot_to_object_attr(slot2obj, obj_attr_feat)

    def _prepare_edges_per_slot(
        self,
        edge_inputs: Dict[str, torch.Tensor],
        slot2obj: torch.Tensor,            # [B, K]
    ) -> torch.Tensor:
        """Build per-frame slot-slot edge features by gathering from object-object tensors
        along the slot→object mapping. Unmatched slots produce zero edges."""
        rel = edge_inputs["rel_type"]            # [B, T, N, N]
        dist = edge_inputs["dist_bucket"]
        ttc = edge_inputs["ttc_bucket"]
        mr = edge_inputs["mass_ratio"]
        sm = edge_inputs["same_mat"]
        B, T, N, _ = rel.shape
        K = slot2obj.shape[1]
        valid = (slot2obj >= 0)
        idx = slot2obj.clamp(min=0)                       # [B, K]

        # gather on dim=2 → [B,T,K,N], then on dim=3 → [B,T,K,K]
        def _gather_pair(x: torch.Tensor) -> torch.Tensor:
            x2 = x.gather(2, idx.unsqueeze(1).unsqueeze(-1).expand(B, T, K, N))
            x3 = x2.gather(3, idx.unsqueeze(1).unsqueeze(2).expand(B, T, K, K))
            return x3

        rel_k = _gather_pair(rel)
        dist_k = _gather_pair(dist)
        ttc_k = _gather_pair(ttc)
        mr_k = _gather_pair(mr)
        sm_k = _gather_pair(sm)

        # zero-out rows/cols for unmatched slots
        valid_mat = valid.unsqueeze(1).unsqueeze(-1) & valid.unsqueeze(1).unsqueeze(2)  # [B,1,K,K]
        rel_k = rel_k * valid_mat.long()
        dist_k = dist_k * valid_mat.long()
        ttc_k = ttc_k * valid_mat.long()
        mr_k = mr_k * valid_mat.to(mr_k.dtype)
        sm_k = sm_k * valid_mat.to(sm_k.dtype)

        ef = self.edge_enc(rel_k, dist_k, ttc_k, mr_k, sm_k)           # [B, T, K, K, E]
        return ef

    # ────────────────────────────────────────────────────────────────
    # Main passes
    # ────────────────────────────────────────────────────────────────

    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """[B, T, C, H, W] → slots [B, T, K, D]."""
        return self.slot_enc(video)

    def decode_slots(self, slots: torch.Tensor) -> torch.Tensor:
        """[B, T, K, D] → recon [B, T, C, H, W]."""
        B, T, K, D = slots.shape
        flat = slots.reshape(B * T, K, D)
        recon, _, _ = self.decoder(flat)
        C = recon.shape[1]
        return recon.reshape(B, T, C, self.cfg.image_size, self.cfg.image_size)

    def dynamics_forward(
        self,
        slots_hist: torch.Tensor,             # [B, T_obs, K, D_slot]
        rollout_steps: int,
        object_attrs: Dict[str, torch.Tensor],
        rule_flag_ids: Optional[torch.Tensor],
        rule_text_emb: Optional[torch.Tensor],
        rule_mask: Optional[torch.Tensor],
        edge_inputs: Dict[str, torch.Tensor],  # for both history and future; future edges may be zeros
        slot2obj: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Autoregressively roll out slots ``rollout_steps`` frames into the future."""
        cfg = self.cfg
        B, T_obs, K, _ = slots_hist.shape

        # 1) Rule conditioning (shared across all time steps)
        rule_tokens, rule_global, rule_kpm = self._prepare_rules(
            rule_flag_ids, rule_text_emb, rule_mask,
        )

        # 2) Alignment (if not pre-computed) and attribute feature per slot
        obj_attr_feat = self.attr_enc(object_attrs)        # [B, N, attr_dim]
        if slot2obj is None:
            slot2obj = self.aligner.match(slots_hist, object_attrs["color"],
                                          object_attrs.get("mask"))
        attr_per_slot = self._prepare_attr_per_slot(slot2obj, obj_attr_feat)   # [B, K, attr_dim]

        # 3) Edge features per frame (history) — future frames we'll pad zeros later
        edge_feat_hist = self._prepare_edges_per_slot(edge_inputs, slot2obj)   # [B, T_all, K, K, E]
        # (caller passes edge_inputs with T = T_obs + T_future; we'll slice as needed)

        slots_all = slots_hist          # [B, T_obs, K, D_slot]
        T_all_edges = edge_feat_hist.shape[1]

        preds_phys = []
        for step in range(rollout_steps):
            T_cur = slots_all.shape[1]
            # Project slot_dim → d_model and add attr, time+slot PE
            x = self.slot_proj_in(slots_all) + self.attr_proj(attr_per_slot).unsqueeze(1)
            x = x + self.time_emb[:, :T_cur] + self.slot_emb

            if T_cur <= T_all_edges:
                ef = edge_feat_hist[:, :T_cur]
            else:
                pad_t = T_cur - T_all_edges
                z = edge_feat_hist.new_zeros(B, pad_t, K, K, cfg.edge_feat_dim)
                ef = torch.cat([edge_feat_hist, z], dim=1)

            x_out = self.dynamics(x, ef, rule_tokens, rule_global, rule_kpm)
            next_slot_feat = x_out[:, -1]                             # [B, K, D]
            phys = self.phys_head(next_slot_feat)                      # [B, K, 4]
            preds_phys.append(phys)

            # residual from latest observed slot (stability trick from SlotFormer)
            next_slot = slots_all[:, -1] + self.slot_proj_out(next_slot_feat)
            slots_all = torch.cat([slots_all, next_slot.unsqueeze(1)], dim=1)

        slots_future = slots_all[:, T_obs:]                            # [B, T_future, K, D_slot]
        return {
            "slots_future": slots_future,
            "slot2obj": slot2obj,
            "attr_per_slot": attr_per_slot,
            "rule_global": rule_global,
            "rule_tokens": rule_tokens,
            "phys": torch.stack(preds_phys, dim=1),                   # [B, T_future, K, 4]
        }

    # ────────────────────────────────────────────────────────────────
    # Full training forward
    # ────────────────────────────────────────────────────────────────

    def forward(
        self,
        video: torch.Tensor,                    # [B, T_total, C, H, W]
        object_attrs: Dict[str, torch.Tensor],
        edge_inputs: Dict[str, torch.Tensor],   # T = T_total frames
        rule_flag_ids: Optional[torch.Tensor] = None,
        rule_text_emb: Optional[torch.Tensor] = None,
        rule_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        cfg = self.cfg
        T_obs = cfg.num_observation_frames
        T_total = video.shape[1]
        T_future = T_total - T_obs

        slots_all = self.encode_video(video)                   # [B, T_total, K, D_slot]
        slots_hist = slots_all[:, :T_obs]
        slots_future_gt = slots_all[:, T_obs:]

        out = self.dynamics_forward(
            slots_hist=slots_hist,
            rollout_steps=T_future,
            object_attrs=object_attrs,
            rule_flag_ids=rule_flag_ids,
            rule_text_emb=rule_text_emb,
            rule_mask=rule_mask,
            edge_inputs=edge_inputs,
        )

        # Decode all predicted future slots back to images
        recon_future = self.decode_slots(out["slots_future"])
        recon_hist = self.decode_slots(slots_hist)
        out.update({
            "slots_all": slots_all,
            "slots_future_gt": slots_future_gt,
            "recon_future": recon_future,
            "recon_hist": recon_hist,
            "video_future": video[:, T_obs:],
            "video_hist": video[:, :T_obs],
        })
        return out
