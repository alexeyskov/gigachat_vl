"""Frozen Giga experts in grouped BF16 matmuls for projector-only training.

NF4 values are dequantized once. Each LoRA remains two separate projections so
that every base checkpoint, router and learned update keeps its own role.
"""

import types

import torch
from torch import nn


class FrozenProjection(nn.Module):
    def __init__(self, bank, name):
        super().__init__()
        if hasattr(bank, "expert_modules"):
            from bitsandbytes.functional import dequantize_4bit

            parts = [getattr(expert, name) for expert in bank.expert_modules]
            weights = [p.base.weight for p in parts]
            self.register_buffer(
                "weight",
                torch.stack(
                    [dequantize_4bit(w.data, w.quant_state).to(torch.bfloat16) for w in weights]
                ),
            )
            for key in ("lora_A", "lora_B"):
                self.register_buffer(
                    key, torch.stack([getattr(p, key).to(torch.bfloat16) for p in parts])
                )
            self.scale = parts[0].scaling
        else:
            self.register_buffer("weight", getattr(bank, name).detach().to(torch.bfloat16))
            self.lora_A = None

    def forward(self, x, offsets):
        def mm(value, weight):
            return torch._grouped_mm(value.contiguous(), weight.transpose(1, 2), offs=offsets)

        value = mm(x, self.weight)
        if self.lora_A is not None:
            value = value + mm(mm(x, self.lora_A), self.lora_B) * self.scale
        return value


class FrozenBank(nn.Module):
    def __init__(self, bank):
        super().__init__()
        self.up = FrozenProjection(bank, "gate_up_proj")
        self.down = FrozenProjection(bank, "down_proj")
        self.num_experts = len(self.up.weight)
        self.act = bank.act_fn

    def dispatch(self, states, weights, slots, offsets):
        token, slot = slots // weights.shape[1], slots % weights.shape[1]
        g, u = self.up(states[token].bfloat16(), offsets).chunk(2, -1)
        value = self.down((self.act(g) * u).contiguous(), offsets)
        out = torch.zeros_like(states)
        out.index_add_(0, token, (value * weights[token, slot, None]).to(states.dtype))
        return out

    def forward(self, states, indices, weights):
        flat = indices.reshape(-1)
        offsets = torch.bincount(flat, minlength=self.num_experts).cumsum(0, dtype=torch.int32)
        return self.dispatch(states, weights, flat.argsort(stable=True), offsets)


def original_dispatch(layer, states, visual, weights, order, counts, k):
    counts = counts[: layer.old_count]
    offsets = torch.tensor(counts, device=states.device, dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )
    return layer.experts.dispatch(states, weights, order[: sum(counts)], offsets)


@torch.no_grad()
def group_frozen_experts(model):
    receipt = []
    for layer in model.base.model.layers:
        moe = layer.mlp
        if not hasattr(moe, "experts"):
            continue
        before = moe.experts
        if any(p.requires_grad for p in before.parameters()):
            raise ValueError("Grouped dispatch is for frozen experts only")
        bank = FrozenBank(before)
        # Check every bank on all its experts against its original real CUDA path.
        h = bank.up.weight.shape[-1]
        n = bank.num_experts
        x = torch.randn(n, h, device="cuda", dtype=torch.bfloat16) * 0.2
        indices = torch.arange(n, device="cuda")[:, None]
        weights = torch.ones(n, 1, device="cuda", dtype=torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a, b = before(x, indices, weights).float(), bank(x, indices, weights).float()
        relative = ((a - b).norm() / a.norm().clamp_min(1e-10)).item()
        if not relative < 0.035:
            raise ValueError(f"Expert materialization mismatch {relative}")
        receipt.append(relative)
        moe.experts = bank
        if hasattr(moe, "old_count"):
            moe._grouped_original_dispatch = types.MethodType(original_dispatch, moe)
    if len(receipt) != 25:
        raise ValueError("Expected all 25 Giga MoE layers")
    return receipt
