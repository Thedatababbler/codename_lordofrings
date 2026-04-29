"""Configuration for SlotWorldModel."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class SlotWorldConfig:
    # ── Data ──────────────────────────────────────────────────────────
    image_size: int = 128
    num_slots: int = 6
    num_channels: int = 3

    # ── Slot encoder / decoder ────────────────────────────────────────
    slot_dim: int = 192
    slot_iters: int = 3
    encoder_hidden: int = 64
    decoder_hidden: int = 64
    # PyTorch checkpoint (see ``savi_ckpt.load_slot_encoder_state_dict``). Empty = random init.
    savi_encoder_ckpt: str = ""
    freeze_savi_encoder: bool = True

    # ── Dynamics ──────────────────────────────────────────────────────
    d_model: int = 192
    num_heads: int = 4
    num_layers: int = 4
    ffn_mult: int = 4
    dropout: float = 0.1

    # ── Attribute / rule / edge conditioning ──────────────────────────
    attr_dim: int = 32               # per-slot attribute feature dim
    rule_dim: int = 64               # global rule vector dim (for AdaLN)
    rule_token_dim: Optional[int] = None  # defaults to d_model
    max_rule_tokens: int = 16
    text_encoder_dim: int = 384      # e.g. all-MiniLM-L6-v2 hidden size

    # attribute vocab sizes (tune to dataset)
    num_colors: int = 16
    num_materials: int = 8
    num_shapes: int = 8
    mass_buckets: int = 8
    size_buckets: int = 8

    # edge schema
    num_relation_types: int = 12      # approaching / colliding / resting_on / ...
    num_distance_buckets: int = 3     # near / medium / far
    num_ttc_buckets: int = 4          # imminent / 1-2 / 5+ / never
    edge_feat_dim: int = 48

    # ── Rollout ───────────────────────────────────────────────────────
    num_observation_frames: int = 6
    num_rollout_frames: int = 10

    # ── Losses ────────────────────────────────────────────────────────
    w_recon: float = 1.0
    w_lpips: float = 0.5
    w_position: float = 0.0          # set > 0 if GT positions available
    w_rule_consistency: float = 0.0
    w_color_probe: float = 0.1       # aligner training signal
    foreground_weight: float = 5.0   # foreground pixels get this multiplier in reconstruction loss
    foreground_threshold: float = 0.10  # colorfulness threshold for foreground mask
    foreground_dilate: int = 3       # dilate fg mask to cover object boundaries

    # ── Training ──────────────────────────────────────────────────────
    batch_size: int = 4
    lr: float = 1e-4
    weight_decay: float = 1e-6
    num_train_steps: int = 200_000
    warmup_steps: int = 1_000
    clip_grad: float = 1.0
    seed: int = 42

    # ── Rule categories (for consistency loss) ────────────────────────
    rule_flags: List[str] = field(default_factory=lambda: [
        "boundary_reflection",
        "elastic_collision",
        "friction_decay",
        "heavy_deflect_less",
        "stationary_requires_force",
    ])

    def resolve(self) -> "SlotWorldConfig":
        """Fill in derived defaults."""
        if self.rule_token_dim is None:
            self.rule_token_dim = self.d_model
        return self
