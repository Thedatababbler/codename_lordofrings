"""Minimal SAVi-style slot encoder + spatial-broadcast decoder.

This is a lightweight, self-contained implementation meant to get the pipeline
running end-to-end. For serious experiments, plug in a pre-trained SAVi /
SlotFormer slot encoder via the same interface (encode → [B, T, K, D]).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Position embedding for 2-D feature maps
# ---------------------------------------------------------------------------


class SoftPositionEmbed(nn.Module):
    def __init__(self, hidden_size: int, grid_size: int):
        super().__init__()
        self.dense = nn.Linear(4, hidden_size)
        self.register_buffer("grid", self._build_grid(grid_size), persistent=False)

    @staticmethod
    def _build_grid(g: int) -> torch.Tensor:
        y, x = torch.meshgrid(
            torch.linspace(0, 1, g), torch.linspace(0, 1, g), indexing="ij"
        )
        stacked = torch.stack([x, y, 1 - x, 1 - y], dim=-1)  # [g, g, 4]
        return stacked.unsqueeze(0)                            # [1, g, g, 4]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, g, g, C]
        return x + self.dense(self.grid)


# ---------------------------------------------------------------------------
# Slot Attention module
# ---------------------------------------------------------------------------


class SlotAttention(nn.Module):
    def __init__(self, num_slots: int, slot_dim: int, input_dim: int,
                 iters: int = 3, eps: float = 1e-8, hidden_mult: int = 2):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.iters = iters
        self.eps = eps

        self.slots_mu = nn.Parameter(torch.randn(1, 1, slot_dim) * 0.02)
        self.slots_logsigma = nn.Parameter(torch.zeros(1, 1, slot_dim))

        self.to_q = nn.Linear(slot_dim, slot_dim)
        self.to_k = nn.Linear(input_dim, slot_dim)
        self.to_v = nn.Linear(input_dim, slot_dim)

        self.gru = nn.GRUCell(slot_dim, slot_dim)
        self.mlp = nn.Sequential(
            nn.Linear(slot_dim, hidden_mult * slot_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_mult * slot_dim, slot_dim),
        )
        self.norm_in = nn.LayerNorm(input_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)
        self.norm_pre_ff = nn.LayerNorm(slot_dim)

    def forward(self, inputs: torch.Tensor,
                init_slots: torch.Tensor | None = None) -> torch.Tensor:
        # inputs: [B, N, Ci]
        B, N, _ = inputs.shape
        inputs = self.norm_in(inputs)
        k = self.to_k(inputs)
        v = self.to_v(inputs)

        if init_slots is None:
            mu = self.slots_mu.expand(B, self.num_slots, -1)
            sigma = self.slots_logsigma.exp().expand(B, self.num_slots, -1)
            slots = mu + sigma * torch.randn_like(mu)
        else:
            slots = init_slots

        for _ in range(self.iters):
            slots_prev = slots
            slots_n = self.norm_slots(slots)
            q = self.to_q(slots_n)
            dots = torch.einsum("bid,bjd->bij", q, k) * (self.slot_dim ** -0.5)
            attn = dots.softmax(dim=1) + self.eps      # compete over slots
            attn = attn / attn.sum(dim=-1, keepdim=True)
            updates = torch.einsum("bjd,bij->bid", v, attn)

            slots = self.gru(updates.reshape(-1, self.slot_dim),
                             slots_prev.reshape(-1, self.slot_dim))
            slots = slots.reshape(B, self.num_slots, self.slot_dim)
            slots = slots + self.mlp(self.norm_pre_ff(slots))
        return slots


# ---------------------------------------------------------------------------
# CNN Encoder → features → Slot Attention
# ---------------------------------------------------------------------------


class SlotAttentionEncoder(nn.Module):
    """Image → [B, K, slot_dim]. For a video, call frame-by-frame then stack.

    The first frame initializes slots from the learned prior; subsequent frames
    can initialize from the previous frame's slots to preserve identity.
    """

    def __init__(self, image_size: int, num_slots: int, slot_dim: int,
                 hidden: int = 64, iters: int = 3, num_channels: int = 3):
        super().__init__()
        self.image_size = image_size
        self.cnn = nn.Sequential(
            nn.Conv2d(num_channels, hidden, 5, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 5, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 5, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 5, padding=2), nn.ReLU(inplace=True),
        )
        self.pos_emb = SoftPositionEmbed(hidden, image_size)
        self.mlp = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
        )
        self.slot_attn = SlotAttention(num_slots, slot_dim, hidden, iters=iters)

    def encode_frame(self, img: torch.Tensor,
                     init_slots: torch.Tensor | None = None) -> torch.Tensor:
        # img: [B, C, H, W] in [0,1]
        B, _, H, W = img.shape
        x = self.cnn(img)                             # [B, hid, H, W]
        x = x.permute(0, 2, 3, 1)                     # [B, H, W, hid]
        x = self.pos_emb(x)
        x = x.reshape(B, H * W, -1)
        x = self.mlp(x)
        return self.slot_attn(x, init_slots=init_slots)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """video: [B, T, C, H, W] → slots [B, T, K, D]. Slots initialized
        autoregressively to maintain identity."""
        B, T, C, H, W = video.shape
        slots_list = []
        prev = None
        for t in range(T):
            prev = self.encode_frame(video[:, t], init_slots=prev)
            slots_list.append(prev)
        return torch.stack(slots_list, dim=1)


# ---------------------------------------------------------------------------
# Spatial-broadcast decoder: slots → image + alpha mask
# ---------------------------------------------------------------------------


class SpatialBroadcastDecoder(nn.Module):
    def __init__(self, image_size: int, slot_dim: int,
                 hidden: int = 64, num_channels: int = 3,
                 initial_size: int = 16):
        super().__init__()
        self.image_size = image_size
        self.initial_size = initial_size
        self.slot_dim = slot_dim
        self.pos_emb = SoftPositionEmbed(slot_dim, initial_size)

        # upsample by factors of 2 until we reach image_size
        layers = []
        cur = initial_size
        in_ch = slot_dim
        while cur < image_size:
            layers += [nn.ConvTranspose2d(in_ch, hidden, 5, stride=2,
                                          padding=2, output_padding=1),
                       nn.ReLU(inplace=True)]
            in_ch = hidden
            cur *= 2
        layers += [nn.Conv2d(in_ch, hidden, 5, padding=2), nn.ReLU(inplace=True),
                   nn.Conv2d(hidden, num_channels + 1, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def decode_slots(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """slots: [B*K, D] → (rgb [B*K, 3, H, W], alpha [B*K, 1, H, W])."""
        BK, D = slots.shape
        x = slots.view(BK, D, 1, 1).expand(BK, D, self.initial_size, self.initial_size)
        x = x.permute(0, 2, 3, 1)
        x = self.pos_emb(x)
        x = x.permute(0, 3, 1, 2)
        out = self.net(x)
        # output may be slightly bigger than image_size; center-crop
        if out.shape[-1] != self.image_size:
            off = (out.shape[-1] - self.image_size) // 2
            out = out[..., off:off + self.image_size, off:off + self.image_size]
        rgb = torch.sigmoid(out[:, :-1])
        alpha = out[:, -1:]
        return rgb, alpha

    def forward(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """slots: [B, K, D] → (recon [B, 3, H, W], rgbs [B, K, 3, H, W], masks [B, K, 1, H, W])."""
        B, K, D = slots.shape
        rgb, alpha = self.decode_slots(slots.reshape(B * K, D))
        H, W = rgb.shape[-2], rgb.shape[-1]
        rgb = rgb.view(B, K, 3, H, W)
        alpha = alpha.view(B, K, 1, H, W)
        masks = F.softmax(alpha, dim=1)
        recon = (rgb * masks).sum(dim=1)
        return recon, rgb, masks
