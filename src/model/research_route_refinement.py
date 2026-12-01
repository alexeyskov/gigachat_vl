"""Post-load routing refinements for the original, SHA-bound Giga R3 and R5."""

import torch
from torch import nn
from torch.nn import functional as F

from src.model.research_additive_visual_v1 import (
    AdditiveVisualMoE,
    CausalVisualTransformer,
)
from src.model.research_common_pool_v1 import CommonPacked


class MaskedVisualTransformer(CausalVisualTransformer):
    """Apply each expert's modality odds to the causal softmax as a key prior."""

    def forward(self, context, valid, query_flat, query_positions, source_gates):
        rows, pos = query_flat, query_positions
        batch, length, width = context.shape
        head_width = width // self.heads
        source = self.norm1(context)
        counts = torch.bincount(rows, minlength=batch)
        slot = (
            torch.arange(len(pos), device=pos.device)
            - (counts.cumsum(0) - counts)[rows]
        )
        q = self.q(source[rows, pos]).reshape(-1, self.heads, head_width)
        packed = q.new_zeros(batch, int(counts.max()), self.heads, head_width)
        packed[rows, slot] = q
        ends = pos.new_full(packed.shape[:2], -1)
        ends[rows, slot] = pos
        eligible = (
            torch.arange(length, device=pos.device) <= ends[:, :, None]
        ) & valid[:, None]
        prior = torch.logit(source_gates.float(), eps=1e-5)
        bias = prior[:, None, :].masked_fill(~eligible, -torch.inf)
        k = (
            self.k(source)
            .reshape(batch, length, self.heads, head_width)
            .transpose(1, 2)
        )
        v = (
            self.v(source)
            .reshape(batch, length, self.heads, head_width)
            .transpose(1, 2)
        )
        v = v * source_gates[:, None, :, None].to(v.dtype)
        attended = F.scaled_dot_product_attention(
            packed.transpose(1, 2), k, v, attn_mask=bias[:, None].to(q.dtype)
        )
        hidden = context[rows, pos] + self.o(
            attended.transpose(1, 2)[rows, slot].reshape(-1, width)
        )
        return hidden + self.ffn(self.norm2(hidden))


class MixedVisualMoE(AdditiveVisualMoE):
    """Keep native top-k; allocate output amplitude by receiving token modality."""

    def forward(self, hidden_states):
        bank = self.visual_experts
        native = self.original(hidden_states)
        shape = hidden_states.shape[:2]
        cached = bank.cache_enabled and bank._context is not None
        if cached and (shape[0] != bank._context.shape[0] or shape[1] != 1):
            raise ValueError("Expected one decode position per prefilled request")
        visual = torch.zeros(shape, device=hidden_states.device, dtype=torch.bool)
        valid = torch.ones_like(visual)
        if not cached:
            visual = visual if self._modality_mask is None else self._modality_mask
            valid = valid if self._attention_mask is None else self._attention_mask
            if visual.shape != shape or valid.shape != shape:
                raise ValueError("Modality masks differ from actual input")
        active = (visual & valid).cumsum(1).gt(0)
        if cached:
            active = active | (bank._visual & bank._valid).any(1, keepdim=True)
        with torch.autocast(
            hidden_states.device.type,
            dtype=torch.bfloat16,
            enabled=hidden_states.is_cuda,
        ):
            delta = bank(hidden_states.to(bank.down.weight.dtype), visual, valid).to(
                native.dtype
            )
        share = (0.25 * self.mix_logits.tanh()[visual.long()] * (active & valid)).to(
            native.dtype
        )
        return native + delta + share.unsqueeze(-1) * (delta - native)


class CalibratedPacked(CommonPacked):
    """Selection-only calibration, without a forced slot or a modality input."""

    def _selection_scores(self, scores, logits, alpha, inputs):
        chosen = super()._selection_scores(scores, logits, alpha, inputs)
        if self.calibration_samples is not None:
            valid = self._attention_mask.reshape(-1)
            with torch.no_grad():
                old_boundary = (
                    chosen[:, : self.old_count].topk(self.top_k).values[:, -1]
                )
                best_new = chosen[:, self.old_count :].amax(-1)
                self.calibration_samples.append(
                    (old_boundary - best_new)[valid].detach()
                )
        return torch.cat(
            (chosen[:, : self.old_count], chosen[:, self.old_count :] + self.admission),
            -1,
        )


class ContentCalibratedPacked(CommonPacked):
    """Interpolate two train-fitted admission thresholds using token content alone."""

    def _selection_scores(self, scores, logits, alpha, inputs):
        chosen = super()._selection_scores(scores, logits, alpha, inputs)
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            unit = F.normalize(inputs.float(), dim=-1)
            if self.calibration_samples is not None:
                valid = self._attention_mask.reshape(-1)
                visual = self._modality_mask.reshape(-1)[valid]
                gap = chosen[:, : self.old_count].topk(self.top_k).values[
                    :, -1
                ] - chosen[:, self.old_count :].amax(-1)
                self.calibration_samples.append(
                    (unit[valid].detach(), visual, gap[valid].detach())
                )
            position = (unit @ self.admission_direction + self.admission_origin).clamp(
                0.0, 1.0
            )
            offset = torch.lerp(
                self.admission_levels[0], self.admission_levels[1], position
            )
        return torch.cat(
            (
                chosen[:, : self.old_count],
                chosen[:, self.old_count :] + offset[:, None],
            ),
            -1,
        )

    @torch.no_grad()
    def fit_admission(self):
        x, visual, gap = (
            torch.cat(chunks) for chunks in zip(*self.calibration_samples, strict=True)
        )
        a, b = x[~visual].mean(0), x[visual].mean(0)
        difference = b - a
        if difference.square().sum() < 1e-6:
            raise ValueError("Training modality centroids coincide")
        direction = difference / difference.square().sum()
        self.admission_direction.copy_(direction)
        self.admission_origin.copy_(-(a @ direction))
        self.admission_levels.copy_(
            torch.stack([gap[~visual].quantile(0.01), gap[visual].quantile(0.30)])
        )
        self.calibration_samples = None


class OutputDelta(nn.Module):
    def __init__(self, linear, rank=8):
        super().__init__()
        self.base = linear
        self.a = nn.Linear(
            linear.in_features, rank, bias=False, device=linear.weight.device
        )
        self.b = nn.Linear(
            rank, linear.out_features, bias=False, device=linear.weight.device
        )
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + 2 * self.b(self.a(x)).to(x.dtype)


def install(model, method, refined=True, *, content=False):
    """Return a compact state without registering any of the frozen parent weights."""
    model.requires_grad_(False)
    state = nn.ModuleDict()
    kind = AdditiveVisualMoE if method == "R3" else CommonPacked
    layers = [layer for layer in model.base.modules() if isinstance(layer, kind)]
    if len(layers) != 25 or method not in ("R3", "R5"):
        raise ValueError("Expected the Giga R3/R5 architecture")
    for i, layer in enumerate(layers[-4:]):
        entry = nn.Module()
        state[str(i)] = entry
        if method == "R3":
            bank = layer.visual_experts
            if not bank.config.learned_masks or bank.config.mode != "fixed":
                raise ValueError("R3 requires four fixed blocks with learned gates")
            entry.gates = bank.modality_gate_logits
            if refined:
                layer.__class__ = MixedVisualMoE
                for block in bank.blocks:
                    block.__class__ = MaskedVisualTransformer
                entry.mix = layer.mix_logits = nn.Parameter(
                    torch.zeros(2, device=entry.gates.device)
                )
            outputs = [(bank, "up")]
        else:
            entry.router = layer.router_adapter
            if content:
                layer.__class__ = ContentCalibratedPacked
                for name, size in (
                    ("admission_direction", (layer.hidden_size,)),
                    ("admission_origin", ()),
                    ("admission_levels", (2,)),
                ):
                    value = layer.routing_bias.new_zeros(size, dtype=torch.float32)
                    layer.register_buffer(name, value)
                    entry.register_buffer(name, value)
                layer.calibration_samples = None
            elif refined:
                layer.__class__ = CalibratedPacked
                layer.calibration_samples = None
                layer.register_buffer(
                    "admission", torch.zeros((), device=layer.routing_bias.device)
                )
                entry.register_buffer("admission", layer.admission)
            outputs = [(e, "down_proj") for e in layer.visual_experts]
        for j, (owner, attr) in enumerate(outputs):
            delta = OutputDelta(getattr(owner, attr))
            setattr(owner, attr, delta)
            entry.add_module(f"a{j}", delta.a)
            entry.add_module(f"b{j}", delta.b)
    state.requires_grad_(True)
    return state, layers[-4:]
