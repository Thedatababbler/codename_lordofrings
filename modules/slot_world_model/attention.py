"""Edge-biased multi-head self-attention.

Implements:
  A^h_ij = (q_i^h · (k_j^h + φ_k^h(e_ij))) / sqrt(d) + b^h_ij
  v_j^h  = v_j^h + φ_v^h(e_ij)
with a configurable additive attention mask (for temporal causality).

Edge features ``e_ij`` only live within-frame (slot-to-slot at same t); for
cross-time token pairs the contribution is zero.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeBiasedSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, edge_feat_dim: int,
                 dropout: float = 0.0, inject_kv: bool = True):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.inject_kv = inject_kv

        self.to_qkv = nn.Linear(d_model, 3 * d_model)
        self.to_out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # Per-head scalar bias from edge feature
        self.to_bias = nn.Linear(edge_feat_dim, num_heads)
        if inject_kv:
            self.to_k_delta = nn.Linear(edge_feat_dim, d_model)
            self.to_v_delta = nn.Linear(edge_feat_dim, d_model)

        # zero-init → acts as a plain attention at step 0
        nn.init.zeros_(self.to_bias.weight); nn.init.zeros_(self.to_bias.bias)
        if inject_kv:
            nn.init.zeros_(self.to_k_delta.weight); nn.init.zeros_(self.to_k_delta.bias)
            nn.init.zeros_(self.to_v_delta.weight); nn.init.zeros_(self.to_v_delta.bias)

    def forward(
        self,
        x: torch.Tensor,                        # [B, L, D]
        edge_feat: Optional[torch.Tensor],      # [B, L, L, E] or None
        attn_mask: Optional[torch.Tensor] = None,  # [B, L, L] additive mask (-inf masked)
    ) -> torch.Tensor:
        B, L, D = x.shape
        H = self.num_heads
        Hd = self.head_dim

        qkv = self.to_qkv(x).reshape(B, L, 3, H, Hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                       # [B, H, L, Hd] each

        # ── edge-conditioned K/V deltas and per-head bias ──────────────────
        bias = None
        if edge_feat is not None:
            # per-head scalar bias [B, H, L, L]
            bias = self.to_bias(edge_feat).permute(0, 3, 1, 2)
            if self.inject_kv:
                # φ_k / φ_v produce full D vectors per (i, j); we aggregate over j at attention time
                dk = self.to_k_delta(edge_feat).reshape(B, L, L, H, Hd)  # [B, L_q, L_k, H, Hd]
                dv = self.to_v_delta(edge_feat).reshape(B, L, L, H, Hd)
                dk = dk.permute(0, 3, 1, 2, 4)                            # [B, H, L_q, L_k, Hd]
                dv = dv.permute(0, 3, 1, 2, 4)
            else:
                dk = dv = None
        else:
            dk = dv = None

        # ── attention scores ──────────────────────────────────────────────
        # base: q @ k^T
        scores = torch.einsum("bhld,bhkd->bhlk", q, k) / (Hd ** 0.5)
        if dk is not None:
            # extra term from edge K delta: for each (l, k), add q_l · dk_{l,k}
            extra = torch.einsum("bhld,bhlkd->bhlk", q, dk) / (Hd ** 0.5)
            scores = scores + extra
        if bias is not None:
            scores = scores + bias
        if attn_mask is not None:
            # attn_mask may be [L, L] (shared across batch/heads) or [B, L, L]
            if attn_mask.dim() == 2:
                scores = scores + attn_mask.unsqueeze(0).unsqueeze(0)
            elif attn_mask.dim() == 3:
                scores = scores + attn_mask.unsqueeze(1)
            else:
                scores = scores + attn_mask

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # base: attn @ v  (+ edge-V per pair contribution)
        out = torch.einsum("bhlk,bhkd->bhld", attn, v)
        if dv is not None:
            out = out + torch.einsum("bhlk,bhlkd->bhld", attn, dv)

        out = out.transpose(1, 2).reshape(B, L, D)
        return self.to_out(out)
