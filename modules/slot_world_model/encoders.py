"""Encoders turning M1 / M2 / M3 outputs into tensors the dynamics model consumes.

AttributeEncoder  — per-object attributes (from M1) → fixed-length feature
RuleEncoder       — rules (from M2) → (rule_tokens, rule_global)
EdgeEncoder       — scene-graph edges (from M3) → typed edge feature per pair
AdaLN             — rule-conditioned adaptive LayerNorm
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from .config import SlotWorldConfig


# ---------------------------------------------------------------------------
# Attribute encoder (M1 output)
# ---------------------------------------------------------------------------


class AttributeEncoder(nn.Module):
    """Map M1 object attributes (color, mass, material, shape, size, ...) to a
    fixed ``attr_dim`` vector per object.

    Accepts a batched dict of attribute indices (already vocab-mapped upstream).
    """

    def __init__(self, cfg: SlotWorldConfig):
        super().__init__()
        self.cfg = cfg
        self.color_emb = nn.Embedding(cfg.num_colors + 1, 16, padding_idx=0)
        self.material_emb = nn.Embedding(cfg.num_materials + 1, 8, padding_idx=0)
        self.shape_emb = nn.Embedding(cfg.num_shapes + 1, 8, padding_idx=0)
        self.mass_emb = nn.Embedding(cfg.mass_buckets + 1, 8, padding_idx=0)
        self.size_emb = nn.Embedding(cfg.size_buckets + 1, 8, padding_idx=0)
        # scalars: elasticity (continuous [0,1]), density, ...
        self.num_scalars = 2
        in_dim = 16 + 8 + 8 + 8 + 8 + self.num_scalars
        self.proj = nn.Sequential(
            nn.Linear(in_dim, cfg.attr_dim),
            nn.GELU(),
            nn.Linear(cfg.attr_dim, cfg.attr_dim),
        )
        self.null_vec = nn.Parameter(torch.zeros(cfg.attr_dim))

    def forward(self, attrs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        attrs keys: color, material, shape, mass, size all LongTensor [B, N]
                    scalars FloatTensor [B, N, num_scalars]
                    mask BoolTensor [B, N]  (True = valid object)
        Returns: [B, N, attr_dim]
        """
        x = torch.cat([
            self.color_emb(attrs["color"]),
            self.material_emb(attrs["material"]),
            self.shape_emb(attrs["shape"]),
            self.mass_emb(attrs["mass"]),
            self.size_emb(attrs["size"]),
            attrs["scalars"],
        ], dim=-1)
        h = self.proj(x)
        if "mask" in attrs:
            m = attrs["mask"].unsqueeze(-1).to(h.dtype)
            h = h * m + self.null_vec * (1 - m)
        return h


# ---------------------------------------------------------------------------
# Rule encoder (M2 output)
# ---------------------------------------------------------------------------


class RuleEncoder(nn.Module):
    """Convert a list of rules into (rule_tokens, rule_global).

    Supports two source modes:
      - ``text_emb`` : [B, N_rules, text_encoder_dim] pre-computed text embeddings
                       (from any sentence encoder; we don't bundle one to keep deps light).
      - ``flag_vector``: [B, num_flags] binary vector of canonical rule flags
                         (for consistency loss and a quick baseline).

    Either or both can be given; both are concatenated into the rule tokens.
    """

    def __init__(self, cfg: SlotWorldConfig):
        super().__init__()
        self.cfg = cfg
        tok_dim = cfg.rule_token_dim or cfg.d_model
        self.rule_type_emb = nn.Embedding(len(cfg.rule_flags) + 1, tok_dim, padding_idx=0)
        self.text_proj = nn.Linear(cfg.text_encoder_dim, tok_dim)
        self.no_text = nn.Parameter(torch.zeros(tok_dim))  # placeholder for missing text

        # AttnPool → rule_global
        self.pool_query = nn.Parameter(torch.randn(1, 1, tok_dim) * 0.02)
        self.pool_attn = nn.MultiheadAttention(tok_dim, num_heads=4, batch_first=True)
        self.to_global = nn.Linear(tok_dim, cfg.rule_dim)

        # learned [PAD] token for padding positions
        self.pad_token = nn.Parameter(torch.zeros(tok_dim))

    def forward(
        self,
        flag_ids: Optional[torch.Tensor] = None,   # [B, N_rules] long (0 = PAD)
        text_emb: Optional[torch.Tensor] = None,   # [B, N_rules, text_dim] float
        token_mask: Optional[torch.Tensor] = None, # [B, N_rules] bool  (True = real)
    ):
        assert flag_ids is not None or text_emb is not None, "need at least one rule source"
        B = flag_ids.size(0) if flag_ids is not None else text_emb.size(0)
        N = flag_ids.size(1) if flag_ids is not None else text_emb.size(1)

        if flag_ids is not None:
            type_tok = self.rule_type_emb(flag_ids)           # [B, N, D]
        else:
            type_tok = torch.zeros(B, N, self.rule_type_emb.embedding_dim,
                                   device=text_emb.device)
        if text_emb is not None:
            txt_tok = self.text_proj(text_emb)                # [B, N, D]
        else:
            txt_tok = self.no_text.expand(B, N, -1)

        tokens = type_tok + txt_tok

        if token_mask is not None:
            # replace padded positions with pad_token (keeps mask information)
            pad = self.pad_token.view(1, 1, -1)
            tokens = torch.where(token_mask.unsqueeze(-1), tokens, pad)

        # Attention-pool to a single global vector
        q = self.pool_query.expand(B, -1, -1)
        kpm = ~token_mask if token_mask is not None else None
        pooled, _ = self.pool_attn(q, tokens, tokens, key_padding_mask=kpm)
        rule_global = self.to_global(pooled.squeeze(1))       # [B, rule_dim]
        return tokens, rule_global


# ---------------------------------------------------------------------------
# Edge encoder (M3 output)
# ---------------------------------------------------------------------------


class EdgeEncoder(nn.Module):
    """Produce a per-pair edge feature from scene-graph relations and attribute deltas.

    Inputs (batched, object-indexed):
      rel_type   : [B, N, N] long     (0 = no-edge / self)
      dist_bucket: [B, N, N] long     (0 = no-edge, 1..3 near/med/far)
      ttc_bucket : [B, N, N] long     (0 = no-edge, 1..4 imminent/1-2/5+/never)
      mass_ratio : [B, N, N] float    (m_i / (m_i + m_j)), 0.5 for same
      same_mat   : [B, N, N] float    (0 or 1)

    Output:
      edge_feat : [B, N, N, edge_feat_dim]
    """

    def __init__(self, cfg: SlotWorldConfig):
        super().__init__()
        self.cfg = cfg
        self.rel_emb = nn.Embedding(cfg.num_relation_types + 1, 16, padding_idx=0)
        self.dist_emb = nn.Embedding(cfg.num_distance_buckets + 1, 8, padding_idx=0)
        self.ttc_emb = nn.Embedding(cfg.num_ttc_buckets + 1, 8, padding_idx=0)
        in_dim = 16 + 8 + 8 + 2  # scalars: mass_ratio, same_mat
        self.proj = nn.Sequential(
            nn.Linear(in_dim, cfg.edge_feat_dim),
            nn.GELU(),
            nn.Linear(cfg.edge_feat_dim, cfg.edge_feat_dim),
        )

    def forward(
        self,
        rel_type: torch.Tensor,
        dist_bucket: torch.Tensor,
        ttc_bucket: torch.Tensor,
        mass_ratio: torch.Tensor,
        same_mat: torch.Tensor,
    ) -> torch.Tensor:
        cat = torch.cat([
            self.rel_emb(rel_type),
            self.dist_emb(dist_bucket),
            self.ttc_emb(ttc_bucket),
            mass_ratio.unsqueeze(-1),
            same_mat.unsqueeze(-1),
        ], dim=-1)
        return self.proj(cat)


# ---------------------------------------------------------------------------
# Adaptive LayerNorm (rule-conditioned)
# ---------------------------------------------------------------------------


class AdaLN(nn.Module):
    """x_out = (1 + γ(r)) * LN(x) + β(r). Initialized so that at step 0 it acts as a plain LN."""

    def __init__(self, d_model: int, cond_dim: int):
        super().__init__()
        self.ln = nn.LayerNorm(d_model, elementwise_affine=False)
        self.to_scale_shift = nn.Linear(cond_dim, 2 * d_model)
        nn.init.zeros_(self.to_scale_shift.weight)
        nn.init.zeros_(self.to_scale_shift.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: [..., D]; cond: [B, cond_dim]
        h = self.ln(x)
        ss = self.to_scale_shift(cond)                 # [B, 2D]
        scale, shift = ss.chunk(2, dim=-1)
        # broadcast over leading dims of x
        while scale.dim() < x.dim():
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
        return h * (1.0 + scale) + shift
