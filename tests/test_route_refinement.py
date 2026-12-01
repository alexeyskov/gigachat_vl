import copy

import torch
from torch import nn

from src.model.research_additive_visual_v1 import (
    CausalVisualTransformer,
    VisualBranchConfig,
)
from src.model.research_route_refinement import MaskedVisualTransformer, MixedVisualMoE


def test_prior_is_neutral_with_equal_gates_and_remains_causal():
    torch.manual_seed(3)
    config = VisualBranchConfig(width=8, heads=2, blocks=4, learned_masks=True)
    original = CausalVisualTransformer(config)
    block = copy.deepcopy(original)
    block.__class__ = MaskedVisualTransformer
    x = torch.randn(2, 5, 8)
    rows = torch.tensor([0, 0, 1])
    pos = torch.tensor([1, 2, 2])
    valid = torch.ones(2, 5, dtype=torch.bool)
    gates = torch.full((2, 5), 0.9)
    expected = original(x, valid, rows, pos, gates)
    torch.testing.assert_close(block(x, valid, rows, pos, gates), expected)
    gates[:, 1] = 0.1
    changed = block(x, valid, rows, pos, gates)
    assert not torch.allclose(changed, original(x, valid, rows, pos, gates))
    x[:, 3:] = 100 * torch.randn_like(x[:, 3:])
    torch.testing.assert_close(block(x, valid, rows, pos, gates), changed)
    gates.requires_grad_()
    block(x, valid, rows, pos, gates).sum().backward()
    assert torch.isfinite(gates.grad).all() and gates.grad[:, :3].abs().sum() > 0


def test_native_and_incremental_text_paths_respect_first_image():
    torch.manual_seed(7)
    config = VisualBranchConfig(width=8, heads=2, blocks=4, learned_masks=True)
    layer = MixedVisualMoE(nn.Linear(8, 8), config, 8, smallthinker=False).eval()
    layer.mix_logits = nn.Parameter(torch.tensor([0.8, -0.3]))
    nn.init.normal_(layer.visual_experts.up.weight)
    x = torch.randn(1, 5, 8)
    visual = torch.tensor([[False, False, True, False, False]])
    layer.set_modality_mask(visual)
    with torch.no_grad():
        full = layer(x)
        torch.testing.assert_close(
            full[:, :2], layer.original(x[:, :2]), atol=0, rtol=0
        )
        layer.set_modality_mask(visual[:, :-1])
        layer.visual_experts.cache_enabled = True
        layer(x[:, :-1])
        decoded = layer(x[:, -1:])
        torch.testing.assert_close(decoded, full[:, -1:])
        layer.visual_experts.cache_enabled = False
        layer.visual_experts.clear_cache()
        layer.set_modality_mask(None)
        torch.testing.assert_close(layer(x), layer.original(x), atol=0, rtol=0)


def test_content_calibration_maps_train_centroids_to_distinct_thresholds():
    from types import SimpleNamespace
    from src.model.research_route_refinement import ContentCalibratedPacked

    x = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    visual = torch.tensor([False, False, True, True])
    gap = torch.tensor([0.0, 1.0, 2.0, 3.0])
    layer = SimpleNamespace(
        calibration_samples=[(x, visual, gap)],
        admission_direction=torch.zeros(2),
        admission_origin=torch.zeros(()),
        admission_levels=torch.zeros(2),
    )
    ContentCalibratedPacked.fit_admission(layer)
    z = (x @ layer.admission_direction + layer.admission_origin).clamp(0.0, 1.0)
    torch.testing.assert_close(z, visual.float())
    torch.testing.assert_close(layer.admission_levels, torch.tensor([0.01, 2.3]))
    assert layer.calibration_samples is None
