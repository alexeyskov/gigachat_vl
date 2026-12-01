import torch

from scripts.train_spatial_grounding import group_subcells, detection_weights
from src.eval.research_text_generation import FixedClockTokenizer


def test_fine_grid_is_grouped_by_coarse_cell_then_quadrant():
    cells = torch.arange(64).reshape(1, 64, 1)
    grouped = group_subcells(cells)
    assert grouped[0, 0, :, 0].tolist() == [0, 1, 8, 9]
    assert grouped[0, 4, :, 0].tolist() == [16, 17, 24, 25]
    assert grouped[0, -1, :, 0].tolist() == [54, 55, 62, 63]
    assert torch.equal(grouped.flatten().sort().values, cells.flatten())


def test_only_box_digits_receive_coordinate_weights_with_fixed_clock_wrapper():
    from types import SimpleNamespace

    class CharacterTokenizer:
        def encode(self, text, **kwargs):
            return SimpleNamespace(
                ids=list(map(ord, text)),
                offsets=[(i, i + 1) for i in range(len(text))],
            )

    tok = FixedClockTokenizer(SimpleNamespace(backend_tokenizer=CharacterTokenizer()))
    answer = '[{"bbox_2d":[1,234,567,1000],"label":"plane"}]'
    ids, weights = detection_weights(tok, answer)
    assert len(weights) == len(ids) + 1
    assert weights[answer.index("2d")] == 1
    for coord in ["234", "567", "1000"]:
        i = answer.index(coord)
        assert weights[i : i + len(coord)] == [4.0] + [2.0] * (len(coord) - 1)
    assert detection_weights(tok, "[]")[1] == [1.0, 1.0, 1.0]
