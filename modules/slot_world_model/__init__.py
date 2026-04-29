"""Slot-based world model with LLM-extracted rules / attributes / relations.

A NEW module that does NOT touch M1/M2/M3/M5v2 code; it *consumes* their
outputs (attribute_db, rule_db, scene_graphs) as conditioning and trains a
SlotFormer-style latent rollout model.
"""

from .config import SlotWorldConfig
from .aligner import SlotObjectAligner
from .encoders import AttributeEncoder, RuleEncoder, EdgeEncoder, AdaLN
from .attention import EdgeBiasedSelfAttention
from .dynamics import SlotDynamicsBlock, SlotDynamicsStack
from .slot_backbone import SlotAttentionEncoder, SpatialBroadcastDecoder
from .model import SlotWorldModel
from .losses import ReconstructionLoss, LPIPSLoss, RuleConsistencyLoss, CombinedLoss
from .savi_ckpt import load_slot_encoder_state_dict, freeze_module
from .rule_text_cache import build_rule_cache_for_bundle, encode_rule_texts
from .cophy_dataset import CophySlotWorldDataset, collate_slot_batch

__all__ = [
    "SlotWorldConfig",
    "SlotObjectAligner",
    "AttributeEncoder",
    "RuleEncoder",
    "EdgeEncoder",
    "AdaLN",
    "EdgeBiasedSelfAttention",
    "SlotDynamicsBlock",
    "SlotDynamicsStack",
    "SlotAttentionEncoder",
    "SpatialBroadcastDecoder",
    "SlotWorldModel",
    "ReconstructionLoss",
    "LPIPSLoss",
    "RuleConsistencyLoss",
    "CombinedLoss",
    "load_slot_encoder_state_dict",
    "freeze_module",
    "build_rule_cache_for_bundle",
    "encode_rule_texts",
    "CophySlotWorldDataset",
    "collate_slot_batch",
]
