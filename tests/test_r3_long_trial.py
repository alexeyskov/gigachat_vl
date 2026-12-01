import pytest

from scripts.r3_long_trial import score_pairs
from scripts.r3_long_shuffle_control import second_map
from scripts.report_r3_long_trial import estimate
from scripts.train_r3_long_trial import rank


def test_opposite_image_answer_is_scored_against_the_original_target():
    a = {
        "id": "q1",
        "condition": "correct",
        "source": "rgb1",
        "image": "rgb1",
        "q": "same",
        "pair": ["q1", "q2"],
        "target": "A",
        "choice": "A",
        "prompt_sha256": "prompt",
        "options": {"A": "red", "B": "blue"},
    }
    b = {
        **a,
        "id": "q2",
        "source": "rgb2",
        "image": "rgb2",
        "target": "B",
        "choice": "B",
    }
    results = score_pairs([a, b], [a, b])
    assert [(r["correct"], r["shuffled"]) for r in results] == [(1, 0), (1, 0)]
    assert results[0]["cluster"] == results[1]["cluster"]
    assert estimate([r["cluster"] for r in results], [1.0, 1.0]) == pytest.approx(
        [100.0, 100.0, 100.0]
    )
    with pytest.raises(AssertionError):
        score_pairs([a, b], [a, {**b, "prompt_sha256": "changed"}])


def test_deployment_requires_both_dev_measures_to_improve():
    baseline = {"correct": 80, "gain": 25}
    assert rank({"correct": 85, "gain": 25}, baseline)[0] == 0
    assert rank({"correct": 80, "gain": 40}, baseline)[0] == 0
    assert rank({"correct": 81, "gain": 26}, baseline) > rank(
        {"correct": 100, "gain": 24}, baseline
    )


def test_second_shuffle_excludes_rgb_duplicates_and_first_substitution():
    images = [f"image-{i // 2}" for i in range(40)]
    work = [
        {"id": i, "condition": condition, "image": images[(i + offset) % len(images)]}
        for i in range(len(images))
        for condition, offset in (("correct", 0), ("shuffled", 4))
    ]
    mapping = second_map(work)
    assert mapping == second_map(work)
    assert sorted(r["donor_id"] for r in mapping) == list(range(len(images)))
    assert all(len({r["original"], r["first"], r["replacement"]}) == 3 for r in mapping)
