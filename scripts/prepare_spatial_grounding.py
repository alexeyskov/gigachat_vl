"""Audit train/holdout boundaries and retain all native detection prompt types."""

import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.cache_spatial_grounding import DET, OUT, PRIOR, OLD
from scripts.fit_visual_concepts import scene_data
from scripts.prepare_image_grounding_v1 import read, rows, sha, freeze
from scripts.train_grounded_continuation import BASE


def main():
    reserved = {
        r["image"]["rgb_sha256"]
        for p in (OLD / "data").glob("*.json")
        for r in read(p)["records"]
    }
    for pairs in [BASE / "test.json", BASE / "dev.json", PRIOR / "fresh_test.json"]:
        reserved.update(h for p in read(pairs) for h in p["images"])
    validation = rows(DET / "detection_validation.jsonl")
    reserved.update(h for r in validation for h in r["image_hashes"])
    data = read(BASE / "concept_data.json")
    graphs, graph_sha = scene_data(data)
    det = rows(DET / "detection_train.jsonl")
    retained = [r for r in det if not reserved.intersection(r["image_hashes"])]
    kinds = collections.Counter(r["detection"]["query_kind"] for r in retained)
    replay = read(PRIOR / "replay.json")
    used = set(data["train"])
    used.update(r["image"] for r in replay["vqa"])
    used.update(r["image"] for r in read(BASE / "train_qa.json"))
    for path in [
        BASE / "train.json",
        BASE / "spatial_pairs.json",
        BASE / "scene_choices.json",
        PRIOR / "relations.json",
    ]:
        used.update(h for p in read(path) for h in p["images"])
    if used & reserved or len(kinds) != 4:
        raise ValueError(
            "Training split overlaps a held-out image or lacks a prompt kind"
        )
    suffix = next(
        r["question"].split(" in the image.", 1)[1]
        for r in retained
        if r["detection"]["query_kind"] == "class_all"
    )
    samples = []
    for h in sorted(data["train"]):
        by_class = collections.defaultdict(list)
        for tags, box in graphs[h][0]:
            b = [min(1000, max(0, round(v * 1000))) for v in box]
            if b[0] < b[2] and b[1] < b[3]:
                by_class[tags[0]].append(b)
        for label, boxes in sorted(by_class.items()):
            if len(boxes) > 3:
                continue
            answer = json.dumps(
                [dict(bbox_2d=b, label=label) for b in sorted(boxes)],
                separators=(",", ":"),
            )
            samples.append(
                dict(
                    image=h,
                    q=f"Locate every {label} in the image." + suffix,
                    answer=answer,
                )
            )
    rng = random.Random(42)
    rng.shuffle(samples)
    freeze(OUT / "scene_boxes.json", samples)
    dev_ids = []
    for kind in sorted(kinds):
        group = sorted(
            (r for r in validation if r["detection"]["query_kind"] == kind),
            key=lambda r: r["record_id"],
        )
        dev_ids += [r["record_id"] for r in rng.sample(group, min(6, len(group)))]
    freeze(
        OUT / "protocol.json",
        dict(
            methods=["R2", "R5", "R6"],
            seed=42,
            steps=256,
            updates_between_evaluations=64,
            initial="selected continuous checkpoint of the same method",
            prefix="unchanged 66 tokens; 8x8 local residual onto 4x4 bridge; prefix KV refreshed per optimizer version, stop-gradient",
            selection="0.8 * GQA dev correct + 0.2 * native greedy detection dev positive macro F1 (fractions); include step 0; earliest tie",
            train_detection_ids=[r["record_id"] for r in retained],
            train_detection_kinds=kinds,
            detection_dev_ids=dev_ids,
            previous_replay_kinds=collections.Counter(
                r["detection"]["query_kind"]
                for r in det
                if r["record_id"] in {x["id"] for x in replay["detection"]}
            ),
            scene_queries=len(samples),
            train_excluded_RGB=len(reserved),
            spatial_graph_sha256=graph_sha,
            inputs={
                str(p.relative_to(ROOT)): sha(p)
                for p in [
                    DET / "detection_train.jsonl",
                    DET / "detection_validation.jsonl",
                    PRIOR / "replay.json",
                    PRIOR / "relations.json",
                    BASE / "train_qa.json",
                    BASE / "train.json",
                    BASE / "spatial_pairs.json",
                    BASE / "scene_choices.json",
                    BASE / "dev.json",
                    OUT / "scene_boxes.json",
                ]
            },
        ),
    )
    print("Training data", dict(kinds), "GQA box queries", len(samples), flush=True)


if __name__ == "__main__":
    main()
