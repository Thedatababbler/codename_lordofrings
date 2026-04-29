import torch
import torch.nn as nn
import torch.nn.functional as F

from .slotformer import SlotFormer, build_pos_enc

try:
    from scipy.optimize import linear_sum_assignment as _linear_sum_assignment
except ImportError:  # pragma: no cover
    _linear_sum_assignment = None


def _hungarian(cost):
    cost_np = cost.detach().cpu().numpy()
    if _linear_sum_assignment is not None:
        row, col = _linear_sum_assignment(cost_np)
        return row.tolist(), col.tolist()

    rows, cols, used_cols = [], [], set()
    for _ in range(min(cost_np.shape)):
        best = None
        for r in range(cost_np.shape[0]):
            if r in rows:
                continue
            for c in range(cost_np.shape[1]):
                if c in used_cols:
                    continue
                val = cost_np[r, c]
                if best is None or val < best[2]:
                    best = (r, c, val)
        if best is None:
            break
        rows.append(best[0])
        cols.append(best[1])
        used_cols.add(best[1])
    return rows, cols


class RuleAdapter(nn.Module):
    """Zero-init residual adapter, conditioned by a global rule vector."""

    def __init__(self, d_model, rule_dim, adapter_dim):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.adapter = nn.Sequential(
            nn.Linear(d_model, adapter_dim),
            nn.GELU(),
            nn.Linear(adapter_dim, d_model),
        )
        self.rule_gate = nn.Linear(rule_dim, d_model)
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        nn.init.zeros_(self.rule_gate.weight)
        nn.init.zeros_(self.rule_gate.bias)

    def forward(self, x, rule_global):
        gate = torch.tanh(self.rule_gate(rule_global)).unsqueeze(1)
        return x + gate * self.adapter(self.norm(x))


class SemanticSlotRollouter(nn.Module):
    """SlotFormer rollouter with per-layer rule adapters.

    The base Transformer layout and parameter names are kept close to
    SlotRollouter so pretrained SlotFormer weights can be partially loaded.
    """

    def __init__(
        self,
        num_slots,
        slot_size,
        history_len,
        t_pe='sin',
        slots_pe='',
        d_model=128,
        num_layers=4,
        num_heads=8,
        ffn_dim=512,
        norm_first=True,
        rule_dim=64,
        adapter_dim=64,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.history_len = history_len
        self.rule_dim = rule_dim

        self.in_proj = nn.Linear(slot_size, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            norm_first=norm_first,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=enc_layer, num_layers=num_layers)
        self.rule_adapters = nn.ModuleList([
            RuleAdapter(d_model, rule_dim, adapter_dim)
            for _ in range(num_layers)
        ])
        self.enc_t_pe = build_pos_enc(t_pe, history_len, d_model)
        self.enc_slots_pe = build_pos_enc(slots_pe, num_slots, d_model)
        self.out_proj = nn.Linear(d_model, slot_size)

    def forward(self, x, pred_len, rule_global=None):
        assert x.shape[1] == self.history_len, 'wrong burn-in steps'
        B = x.shape[0]
        if rule_global is None:
            rule_global = x.new_zeros(B, self.rule_dim)

        x = x.flatten(1, 2)
        in_x = x

        enc_pe = self.enc_t_pe.unsqueeze(2).\
            repeat(B, 1, self.num_slots, 1).flatten(1, 2)
        if self.enc_slots_pe is not None:
            slots_pe = self.enc_slots_pe.unsqueeze(1).\
                repeat(B, self.history_len, 1, 1).flatten(1, 2)
            enc_pe = slots_pe + enc_pe

        pred_out = []
        for _ in range(pred_len):
            x = self.in_proj(in_x) + enc_pe
            for layer, adapter in zip(self.transformer_encoder.layers,
                                      self.rule_adapters):
                x = layer(x)
                x = adapter(x, rule_global)
            if self.transformer_encoder.norm is not None:
                x = self.transformer_encoder.norm(x)
            pred_slots = self.out_proj(x[:, -self.num_slots:])
            pred_out.append(pred_slots)
            in_x = torch.cat([in_x[:, self.num_slots:], pred_out[-1]], dim=1)
        return torch.stack(pred_out, dim=1)

    @property
    def dtype(self):
        return self.in_proj.weight.dtype

    @property
    def device(self):
        return self.in_proj.weight.device


class SemanticSlotFormer(SlotFormer):
    """SlotFormer with attribute alignment and rule layer adapters."""

    def __init__(
        self,
        resolution,
        clip_len,
        slot_dict,
        dec_dict,
        rollout_dict,
        loss_dict,
        semantic_dict=None,
        eps=1e-6,
    ):
        self.semantic_dict = semantic_dict or {}
        super().__init__(
            resolution=resolution,
            clip_len=clip_len,
            slot_dict=slot_dict,
            dec_dict=dec_dict,
            rollout_dict=rollout_dict,
            loss_dict=loss_dict,
            eps=eps,
        )

    def _build_rollouter(self):
        self.history_len = self.rollout_dict['history_len']
        rollout_dict = dict(self.rollout_dict)
        rollout_dict.setdefault('rule_dim',
                                self.semantic_dict.get('rule_dim', 64))
        rollout_dict.setdefault(
            'adapter_dim',
            self.semantic_dict.get('rule_adapter_dim',
                                   max(32, rollout_dict['d_model'] // 4)))
        self.rollouter = SemanticSlotRollouter(**rollout_dict)

    def _build_loss(self):
        super()._build_loss()
        self.attr_loss_w = self.semantic_dict.get('attr_probe_loss_w', 0.1)
        self.use_attr_injection = self.semantic_dict.get('use_attr', True)

        color_vocab = self.semantic_dict.get('num_colors', 8)
        material_vocab = self.semantic_dict.get('num_materials', 2)
        shape_vocab = self.semantic_dict.get('num_shapes', 3)
        self.attr_embeds = nn.ModuleDict({
            'color': nn.Embedding(color_vocab + 1, self.slot_size),
            'material': nn.Embedding(material_vocab + 1, self.slot_size),
            'shape': nn.Embedding(shape_vocab + 1, self.slot_size),
        })
        self.attr_probe = nn.ModuleDict({
            'color': nn.Linear(self.slot_size, color_vocab + 1),
            'material': nn.Linear(self.slot_size, material_vocab + 1),
            'shape': nn.Linear(self.slot_size, shape_vocab + 1),
        })
        self.attr_adapter = nn.Sequential(
            nn.LayerNorm(self.slot_size),
            nn.Linear(self.slot_size, self.slot_size),
        )
        nn.init.zeros_(self.attr_adapter[-1].weight)
        nn.init.zeros_(self.attr_adapter[-1].bias)

    def _get_rule_global(self, data_dict, batch_size, device):
        for key in ('rule_global', 'rule_vec', 'rule_emb'):
            if key not in data_dict:
                continue
            rule = data_dict[key].to(device)
            if rule.dim() > 2:
                rule = rule.mean(dim=tuple(range(1, rule.dim() - 1)))
            return rule.float()
        rule_dim = self.semantic_dict.get('rule_dim', 64)
        return torch.zeros(batch_size, rule_dim, device=device)

    def _match_slots_to_objects(self, slot_summary, data_dict):
        B, K, _ = slot_summary.shape
        device = slot_summary.device
        obj_color = data_dict.get('obj_color')
        if obj_color is None:
            return None, None

        obj_color = obj_color.to(device).long()
        obj_material = data_dict.get('obj_material')
        obj_shape = data_dict.get('obj_shape')
        obj_mask = data_dict.get('obj_mask')
        obj_material = None if obj_material is None else obj_material.to(device).long()
        obj_shape = None if obj_shape is None else obj_shape.to(device).long()
        obj_mask = None if obj_mask is None else obj_mask.to(device).bool()

        logits = {name: head(slot_summary) for name, head in self.attr_probe.items()}
        logp = {name: F.log_softmax(val, dim=-1) for name, val in logits.items()}

        slot2obj = torch.full((B, K), -1, dtype=torch.long, device=device)
        for b in range(B):
            if obj_mask is None:
                valid_n = obj_color.shape[1]
            else:
                valid_n = int(obj_mask[b].sum().item())
            if valid_n <= 0:
                continue

            cost = -logp['color'][b][:, obj_color[b, :valid_n]]
            if obj_material is not None:
                cost = cost - logp['material'][b][:, obj_material[b, :valid_n]]
            if obj_shape is not None:
                cost = cost - logp['shape'][b][:, obj_shape[b, :valid_n]]
            row, col = _hungarian(cost)
            for r, c in zip(row, col):
                slot2obj[b, r] = c

        targets = {'color': torch.zeros(B, K, dtype=torch.long, device=device)}
        if obj_material is not None:
            targets['material'] = torch.zeros(B, K, dtype=torch.long, device=device)
        if obj_shape is not None:
            targets['shape'] = torch.zeros(B, K, dtype=torch.long, device=device)

        valid = slot2obj >= 0
        idx = slot2obj.clamp(min=0)
        targets['color'] = torch.where(valid, obj_color.gather(1, idx),
                                       targets['color'])
        if obj_material is not None:
            targets['material'] = torch.where(valid, obj_material.gather(1, idx),
                                              targets['material'])
        if obj_shape is not None:
            targets['shape'] = torch.where(valid, obj_shape.gather(1, idx),
                                           targets['shape'])

        attr_loss = 0.
        for name, tgt in targets.items():
            attr_loss = attr_loss + F.cross_entropy(
                logits[name].reshape(B * K, -1), tgt.reshape(B * K))
        attr_loss = attr_loss / len(targets)
        return slot2obj, (targets, attr_loss)

    def _inject_attributes(self, past_slots, data_dict):
        if not self.use_attr_injection or 'obj_color' not in data_dict:
            return past_slots, None

        slot_summary = past_slots.mean(dim=1)
        slot2obj, aux = self._match_slots_to_objects(slot_summary, data_dict)
        if slot2obj is None:
            return past_slots, None
        targets, attr_loss = aux

        attr = self.attr_embeds['color'](targets['color'])
        if 'material' in targets:
            attr = attr + self.attr_embeds['material'](targets['material'])
        if 'shape' in targets:
            attr = attr + self.attr_embeds['shape'](targets['shape'])
        attr_delta = self.attr_adapter(attr)
        conditioned = past_slots + attr_delta.unsqueeze(1)
        return conditioned, attr_loss

    def rollout(self, past_slots, pred_len, decode=False, with_gt=True,
                rule_global=None):
        B = past_slots.shape[0]
        pred_slots = self.rollouter(past_slots[:, -self.history_len:],
                                    pred_len,
                                    rule_global=rule_global)
        if decode:
            if with_gt:
                T = pred_len + past_slots.shape[1]
                slots = torch.cat([past_slots, pred_slots], dim=1)
            else:
                T = pred_len
                slots = pred_slots
            recon_img, recons, masks, _ = self.decode(slots.flatten(0, 1))
            out_dict = {
                'recon_combined': recon_img,
                'recons': recons,
                'masks': masks,
            }
            out_dict = {k: v.unflatten(0, (B, T)) for k, v in out_dict.items()}
            out_dict['slots'] = slots
            return out_dict
        return pred_slots

    def forward(self, data_dict):
        slots = data_dict['slots']
        assert self.rollout_len + self.history_len == slots.shape[1], \
            f'wrong SlotFormer training length {slots.shape[1]}'
        past_slots = slots[:, :self.history_len]
        gt_slots = slots[:, self.history_len:]

        rule_global = self._get_rule_global(data_dict, slots.shape[0],
                                            slots.device)
        past_slots, attr_loss = self._inject_attributes(past_slots, data_dict)

        if self.use_img_recon_loss:
            out_dict = self.rollout(
                past_slots,
                self.rollout_len,
                decode=True,
                with_gt=False,
                rule_global=rule_global,
            )
            out_dict['pred_slots'] = out_dict.pop('slots')
            out_dict['gt_slots'] = gt_slots
        else:
            pred_slots = self.rollout(
                past_slots,
                self.rollout_len,
                decode=False,
                rule_global=rule_global,
            )
            out_dict = {
                'gt_slots': gt_slots,
                'pred_slots': pred_slots,
            }
        if attr_loss is not None:
            out_dict['attr_probe_loss'] = attr_loss
        return out_dict

    def calc_train_loss(self, data_dict, out_dict):
        loss_dict = super().calc_train_loss(data_dict, out_dict)
        if 'attr_probe_loss' in out_dict:
            loss_dict['attr_probe_loss'] = out_dict['attr_probe_loss']
        return loss_dict
