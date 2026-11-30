import pytest
import torch

from scripts.cache_grounded_continuation import pool
from scripts.train_grounded_continuation import measure, paired_examples
from scripts.train_semantic_continuation import vary
import random


def test_direct_branch_swap_keeps_native_projector_and_position_slots():
    from scripts.eval_direct_grounding import swap_semantic_vectors

    original = torch.arange(4 * 66).reshape(4, 66, 1)
    mixed = swap_semantic_vectors(original)
    for i in range(4):
        for j in range(66):
            semantic = j < 2 or (j - 2) % 4 in (1, 2)
            assert mixed[i, j] == original[(i ^ 1) if semantic else i, j]
    assert torch.equal(swap_semantic_vectors(mixed), original)


def test_pool_keeps_merged_grid_in_raster_order():
    pixels = torch.arange(16).reshape(16, 1).float()
    assert torch.equal(
        pool(dict(features=pixels, metadata={"image_grid_thw": [1, 8, 8]})), pixels.bfloat16()
    )
    with pytest.raises(ValueError):
        pool(dict(features=pixels, metadata={"image_grid_thw": [1, 4, 8]}))


def test_paired_substitution_changes_only_image_and_uses_reverse_prediction():
    pair = dict(
        q="Where?",
        options=["left", "right"],
        ids=["original", "other"],
        images=["rgb_left", "rgb_right"],
        targets=[0, 1],
    )
    examples = paired_examples(pair)
    assert examples[0][0] == examples[1][0]

    class Reader:
        def predict(self, rows):
            return [dict(decoded="A" if h == "rgb_left" else "B") for _, h, _ in rows]

    result = measure(Reader(), [pair])
    assert (result["correct"], result["shuffled"]) == (1, 0)
    assert result["rows"][0]["foreign_prediction"] == result["rows"][1]["prediction"]


def test_multichoice_augmentation_keeps_both_labels_after_reordering():
    pair = dict(q="Where?", options=["left", "right"], images=["1", "2"], targets=[1, 0])
    for seed in range(10):
        changed = vary(pair, {"Where?": {"left", "right", "center", "above"}}, random.Random(seed))
        assert [changed["options"][i] for i in changed["targets"]] == ["right", "left"]


def test_direct_bridge_produces_only_a_fixed_length_continuous_prefix():
    from torch import nn
    from scripts.train_direct_grounding import DirectBridge

    torch.manual_seed(42)
    bridge = DirectBridge(9, 12).eval()
    projector = nn.Sequential(nn.Linear(3584, 12), nn.GELU(), nn.Linear(12, 12))
    features = torch.randn(2, 16, 3584, requires_grad=True)
    tokens = bridge(features, projector, torch.tensor(0.024))
    assert tokens.shape == (2, 66, 12)
    assert not torch.equal(tokens[0], tokens[1])
    tokens[:, :2, 0].sum().backward()
    assert features.grad.abs().sum() > 0 and bridge.semantic.weight.grad.abs().sum() > 0
    assert not hasattr(bridge, "tokenizer") and not hasattr(bridge, "vocab")
