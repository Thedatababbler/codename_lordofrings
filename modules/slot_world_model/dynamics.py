"""SlotDynamics — stacked blocks with AdaLN + edge-biased self-attn + cross-attn to rules + FFN.

Operates on flattened time-slot tokens:
  x ∈ [B, T, K, D]  →  flat [B, T*K, D]

Edge features are provided per (same-time) slot pair and broadcast to zero
across different times. Temporal causality is enforced via an additive mask.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .attention import EdgeBiasedSelfAttention
from .encoders import AdaLN


def _build_tk_edge_feat(
    edge_feat_frame: torch.Tensor,   # [B, T, K, K, E]
    L: int, T: int, K: int,
) -> torch.Tensor:
    """Scatter per-frame KxK edge features into the full L=T*K matrix.

    Pairs at different times get zero (no cross-time edge bias).
    """
    B, _, _, _, E = edge_feat_frame.shape
    out = edge_feat_frame.new_zeros(B, L, L, E)
    for t in range(T):
        out[:, t*K:(t+1)*K, t*K:(t+1)*K] = edge_feat_frame[:, t]
    return out


def _build_causal_mask(T: int, K: int, device) -> torch.Tensor:
    """Additive causal mask: future time steps are masked with -inf.
    Within the same time step, all slots can attend to each other.
    Returns [L, L] where L = T*K.
    """
    time_idx = torch.arange(T, device=device).repeat_interleave(K)     # [L]
    # allow_ij iff time_j <= time_i
    allow = time_idx.unsqueeze(0) <= time_idx.unsqueeze(1)             # [L, L]
    mask = torch.zeros(T * K, T * K, device=device)
    mask = mask.masked_fill(~allow, float("-inf"))
    return mask


class SlotDynamicsBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, rule_dim: int,
                 edge_feat_dim: int, ffn_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.norm1 = AdaLN(d_model, rule_dim)
        self.self_attn = EdgeBiasedSelfAttention(d_model, num_heads, edge_feat_dim, dropout)

        self.norm2 = AdaLN(d_model, rule_dim)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads,
                                                dropout=dropout, batch_first=True)

        self.norm3 = AdaLN(d_model, rule_dim)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_mult * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_mult * d_model, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,                  # [B, L, D]
        edge_feat_flat: Optional[torch.Tensor],  # [B, L, L, E] or None
        attn_mask: torch.Tensor,          # [L, L] additive
        rule_tokens: Optional[torch.Tensor],   # [B, N_r, D] or None
        rule_global: torch.Tensor,        # [B, rule_dim]
        rule_kpm: Optional[torch.Tensor] = None,  # [B, N_r] bool (True=pad)
    ) -> torch.Tensor:
        # 1) self-attn with edge bias + causal time mask
        h = self.norm1(x, rule_global)
        x = x + self.self_attn(h, edge_feat_flat, attn_mask=attn_mask)

        # 2) cross-attention to rule tokens (preserves fine-grained LLM semantics)
        if rule_tokens is not None:
            h = self.norm2(x, rule_global)
            attn_out, _ = self.cross_attn(h, rule_tokens, rule_tokens,
                                          key_padding_mask=rule_kpm)
            x = x + attn_out

        # 3) FFN
        h = self.norm3(x, rule_global)
        x = x + self.ffn(h)
        return x


class SlotDynamicsStack(nn.Module):
    def __init__(self, d_model: int, num_heads: int, num_layers: int,
                 rule_dim: int, edge_feat_dim: int,
                 ffn_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            SlotDynamicsBlock(d_model, num_heads, rule_dim, edge_feat_dim,
                              ffn_mult=ffn_mult, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = AdaLN(d_model, rule_dim)

    def forward(
        self,
        x: torch.Tensor,                       # [B, T, K, D]
        edge_feat_frame: torch.Tensor,         # [B, T, K, K, E]
        rule_tokens: Optional[torch.Tensor],
        rule_global: torch.Tensor,
        rule_kpm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, K, D = x.shape
        L = T * K
        x_flat = x.reshape(B, L, D)
        edge_flat = _build_tk_edge_feat(edge_feat_frame, L, T, K)
        mask = _build_causal_mask(T, K, device=x.device)
        for blk in self.layers:
            x_flat = blk(x_flat, edge_flat, mask, rule_tokens, rule_global, rule_kpm)
        x_flat = self.final_norm(x_flat, rule_global)
        return x_flat.reshape(B, T, K, D)
