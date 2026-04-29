"""SlotObjectAligner — maps arbitrary slot indices ↔ M1-known objects (identified by color).

Trains a lightweight probe head on observation frames to predict the object's
color from the slot vector; at inference we run Hungarian matching between
slots and M1 objects using that probe as cost.

Once matched at t=T_obs, the mapping is reused for the whole rollout because
SlotFormer preserves slot identity across time.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
    _HAS_SCIPY = True
except ImportError:  # pragma: no cover
    _HAS_SCIPY = False

from .config import SlotWorldConfig


def _linear_sum_assignment(cost: torch.Tensor):
    """Hungarian matching. Uses scipy if available, else a simple fallback."""
    cost_np = cost.detach().cpu().numpy()
    if _HAS_SCIPY:
        row, col = _scipy_lsa(cost_np)
        return (
            torch.as_tensor(row, device=cost.device, dtype=torch.long),
            torch.as_tensor(col, device=cost.device, dtype=torch.long),
        )
    # Greedy fallback — acceptable for very small K×N matrices
    K, N = cost_np.shape
    rows, cols = [], []
    used_c = set()
    for _ in range(min(K, N)):
        best = (None, None, 1e9)
        for r in range(K):
            if r in rows:
                continue
            for c in range(N):
                if c in used_c:
                    continue
                if cost_np[r, c] < best[2]:
                    best = (r, c, cost_np[r, c])
        rows.append(best[0])
        cols.append(best[1])
        used_c.add(best[1])
    return (
        torch.tensor(rows, device=cost.device, dtype=torch.long),
        torch.tensor(cols, device=cost.device, dtype=torch.long),
    )


class SlotObjectAligner(nn.Module):
    """Aligns slot indices to M1 object indices via a color-probe + Hungarian.

    Also exposes the color logits for a classification loss (trained jointly).
    """

    def __init__(self, cfg: SlotWorldConfig):
        super().__init__()
        self.cfg = cfg
        self.probe = nn.Sequential(
            nn.Linear(cfg.slot_dim, cfg.slot_dim),
            nn.GELU(),
            nn.Linear(cfg.slot_dim, cfg.num_colors + 1),  # +1 = "background/none"
        )

    def color_logits(self, slots: torch.Tensor) -> torch.Tensor:
        """slots: [..., slot_dim] → [..., num_colors+1]"""
        return self.probe(slots)

    def probe_loss(
        self,
        slots_obs: torch.Tensor,      # [B, T_obs, K, D]
        slot2obj: torch.Tensor,       # [B, K] long, -1 for unmatched slots
        obj_color: torch.Tensor,      # [B, N] long (0 reserved for pad)
    ) -> torch.Tensor:
        """Supervised color prediction on observation frames.

        For each matched slot, its target color is the M1 color of the
        corresponding object; unmatched slots get target 0 ("background/none").
        """
        B, T, K, D = slots_obs.shape
        tgt = torch.zeros(B, K, dtype=torch.long, device=slots_obs.device)
        valid = slot2obj >= 0
        obj_idx = slot2obj.clamp(min=0)
        gathered = obj_color.gather(1, obj_idx)
        tgt = torch.where(valid, gathered, tgt)

        tgt_expanded = tgt.unsqueeze(1).expand(B, T, K).reshape(-1)
        logits = self.color_logits(slots_obs.reshape(-1, D))
        return F.cross_entropy(logits, tgt_expanded, ignore_index=-100)

    @torch.no_grad()
    def match(
        self,
        slots_obs: torch.Tensor,      # [B, T_obs, K, D]
        obj_color: torch.Tensor,      # [B, N] long
        obj_mask: Optional[torch.Tensor] = None,  # [B, N] bool
    ) -> torch.Tensor:
        """Hungarian matching per batch element.

        Returns: slot2obj [B, K] long, -1 for unmatched slots.
        """
        B, T, K, D = slots_obs.shape
        mean_slot = slots_obs.mean(dim=1)                         # [B, K, D]
        logits = self.color_logits(mean_slot)                     # [B, K, C+1]
        logp = F.log_softmax(logits, dim=-1)

        out = torch.full((B, K), -1, dtype=torch.long, device=slots_obs.device)
        for b in range(B):
            N = obj_color.shape[1]
            if obj_mask is not None:
                valid_n = int(obj_mask[b].sum().item())
            else:
                valid_n = N
            if valid_n == 0:
                continue
            colors = obj_color[b, :valid_n]                       # [N_b]
            cost = -logp[b][:, colors]                            # [K, N_b]
            row, col = _linear_sum_assignment(cost)
            for r, c in zip(row.tolist(), col.tolist()):
                out[b, r] = c
        return out

    def slot_to_object_attr(
        self,
        slot2obj: torch.Tensor,              # [B, K] long, -1 for unmatched
        obj_attr: torch.Tensor,              # [B, N, attr_dim]
    ) -> torch.Tensor:
        """Gather attribute vector per slot. Unmatched slots → zeros."""
        B, K = slot2obj.shape
        N, D = obj_attr.shape[1], obj_attr.shape[2]
        valid = (slot2obj >= 0).unsqueeze(-1)
        idx = slot2obj.clamp(min=0).unsqueeze(-1).expand(-1, -1, D)
        gathered = obj_attr.gather(1, idx)
        zero = torch.zeros_like(gathered)
        return torch.where(valid, gathered, zero)
