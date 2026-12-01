"""Check whether the public grounding estimates also hold for a second, fixed substitution."""

import random

from scripts.prepare_image_grounding_v1 import atomic, freeze, read, rows, sha
from scripts.r3_bridge_trial import evaluate_dataset, restore
from scripts.r3_long_trial import OUT, PUBLIC, public_inputs
from scripts.report_r3_long_trial import estimate


def second_map(work):
    own = [r for r in work if r["condition"] == "correct"]
    previous = {r["id"]: r["image"] for r in work if r["condition"] == "shuffled"}
    order = list(range(len(own)))
    random.Random(20261201).shuffle(order)
    for offset in range(1, len(order)):
        by_source = dict(zip(order, order[offset:] + order[:offset], strict=True))
        if all(
            own[j]["image"] not in (own[i]["image"], previous[own[i]["id"]])
            for i, j in by_source.items()
        ):
            return [
                dict(
                    id=r["id"],
                    original=r["image"],
                    first=previous[r["id"]],
                    replacement=own[by_source[i]]["image"],
                    donor_id=own[by_source[i]]["id"],
                )
                for i, r in enumerate(own)
            ]
    raise ValueError("No valid rotation for the frozen public image set")


def prepare_maps():
    for name in PUBLIC:
        freeze(
            OUT / "second_shuffle" / name / "map.json", second_map(public_inputs(name))
        )


def run():
    from scripts.train_r3_long_trial import selected_model

    root = OUT / "second_shuffle"
    prepare_maps()
    for arm in ("finalist", "transfer"):
        model, digest = (
            selected_model(arm) if arm == "finalist" else restore("transfer")
        )
        for name in PUBLIC:
            source = OUT / "heldout" / arm / name
            primary = read(source / "summary.json")
            primary_file = source / "predictions.jsonl"
            if (
                primary["weights"] != digest
                or sha(primary_file) != primary["predictions_sha256"]
            ):
                raise ValueError(
                    "Alternative substitution has no verified matching primary control"
                )
            main = {
                r["id"]: r for r in rows(primary_file) if r["condition"] == "correct"
            }
            directory = root / name / arm
            index = {
                r["id"]: r for r in public_inputs(name) if r["condition"] == "correct"
            }
            mapping = read(root / name / "map.json")
            work = []
            for m in mapping:
                r = index[m["id"]]
                donor = index[m["donor_id"]]
                if r["source"] != m["original"] or donor["image"] != m["replacement"]:
                    raise ValueError(
                        "Second substitution no longer matches actual images"
                    )
                work.append(
                    dict(
                        r,
                        path=donor["path"],
                        image=donor["image"],
                        condition="second_shuffle",
                    )
                )
            freeze(
                directory / "protocol.json",
                dict(
                    trial=sha(OUT / "protocol.json"),
                    weights=digest,
                    map_sha256=sha(root / name / "map.json"),
                    own_predictions_sha256=sha(primary_file),
                    scorer="same pinned VLMEvalKit and native greedy decoding",
                ),
            )
            records = evaluate_dataset(
                model, name, work, directory, fixed_vision_tokens=66
            )
            data = [(main[r["id"]], records[r["id"], "second_shuffle"]) for r in work]
            if not all(
                a["prompt_sha256"] == b["prompt_sha256"]
                and a["options"] == b["options"]
                and a["target"] == b["target"]
                and a["visual_tokens"] == b["visual_tokens"] == [66]
                for a, b in data
            ):
                raise ValueError(
                    "Non-image model inputs changed during second substitution"
                )
            effect, lower, upper = estimate(
                [a["source"] for a, b in data],
                [a["score"] - b["score"] for a, b in data],
            )
            atomic(
                directory / "summary.json",
                dict(
                    arm=arm,
                    dataset=name,
                    n=len(data),
                    own=sum(a["score"] for a, b in data),
                    second_shuffled=sum(b["score"] for a, b in data),
                    gain_pp=round(effect, 4),
                    lower=round(lower, 4),
                    upper=round(upper, 4),
                    predictions_sha256=sha(directory / "predictions.jsonl"),
                ),
            )
        del model
