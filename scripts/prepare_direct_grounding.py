"""Freeze training replay, spatial relations and a fresh image-disjoint GQA validation sample."""

import collections
import io
import itertools
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pyarrow.parquet as pq
import torch
from PIL import Image

from scripts.cache_grounded_continuation import CACHE, save
from scripts.prepare_grounded_continuation import GQA, BASE, OLD
from scripts.prepare_image_grounding_v1 import read, rows, sha, freeze
from scripts.fit_visual_concepts import scene_data
from src.dataset.vision_cache import VisionFeatureCache, image_content_hash, ensure_disk_space

OUT = ROOT / "research_results/direct_grounding_v1"
RUN = ROOT / "runs/research/direct_grounding_v1"
DATA = ROOT / "datasets/research/direct-grounding-v1"
VAL_IMAGES = GQA / "val_balanced_images/val-00000-of-00003.parquet"
VAL_QA = GQA / "val_balanced_instructions/val-00000-of-00001.parquet"


def write_status():
    lines = [
        "# Дообучение GigaChat с численным визуальным входом",
        "",
        "| Модель | Выполнено обновлений | Шаг последней валидации | GQA dev со своей картинкой, % | С чужой, % |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in ("R2", "R5", "R6"):
        run = OUT / method
        journal = run / "progress.jsonl"
        updates = [r for r in rows(journal) if r["event"] == "update"] if journal.exists() else []
        step = max((r["step"] for r in updates), default=0)
        validations = sorted(run.glob("dev_*.json"), key=lambda p: int(p.stem.split("_")[1]))
        cells = "— | — | —"
        if validations:
            latest = validations[-1]
            marks = read(latest)
            cells = f"{latest.stem.split('_')[1]} | {100 * marks['correct']:.2f} | {100 * marks['shuffled']:.2f}"
        lines.append(f"| {method} | {step} / 256 | {cells} |")
    finished = sorted(OUT.glob("R*/public/*/*/summary.json"))
    lines += [
        "",
        "GQA dev используется для выбора весов. Проверка на новых изображениях следует после фиксации трёх чекпойнтов.",
        "",
        f"Завершено внешних условий {len(finished)} из 27.",
    ]
    if finished:
        lines += [
            "",
            "| Модель | Набор | Условие | N | Accuracy или F1, % |",
            "|---|---|---|---:|---:|",
        ]
    for filename in finished:
        method, _, dataset, condition, _ = filename.relative_to(OUT).parts
        cell = read(filename)
        value = 100 * cell["accuracy"] if "accuracy" in cell else cell["primary_score"]
        lines.append(f"| {method} | {dataset} | {condition} | {cell['n']} | {value:.2f} |")
    temp = OUT / f"STATUS.{os.getpid()}.tmp"
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(OUT / "STATUS.md")


def make_pairs(grouped, rng, cap):
    pairs = []
    for q, items in sorted(grouped.items()):
        choices = list(items.items())
        rng.shuffle(choices)
        while len(choices) >= 2:
            h, (a, i) = choices.pop()
            j = next((k for k, (_, v) in enumerate(choices) if v[0] != a), None)
            if j is None:
                continue
            other, (b, oi) = choices.pop(j)
            options = [a, b]
            rng.shuffle(options)
            pairs.append(
                dict(
                    q=q,
                    options=options,
                    images=[h, other],
                    ids=[i, oi],
                    targets=[options.index(a), options.index(b)],
                )
            )
    rng.shuffle(pairs)
    if cap is None:
        return pairs
    result = []
    seen = set()
    for p in pairs:
        if seen.isdisjoint(p["images"]):
            seen.update(p["images"])
            result.append(p)
            if len(result) == cap:
                break
    if len(result) != cap:
        raise ValueError("Insufficient disjoint question pairs")
    return result


def fresh_test(forbidden):
    rng = random.Random(59323)
    by_id = {}
    for batch in pq.ParquetFile(VAL_IMAGES).iter_batches(batch_size=32):
        for r in batch.to_pylist():
            with Image.open(io.BytesIO(r["image"]["bytes"])) as im:
                h = image_content_hash(im)
            if h not in forbidden:
                by_id[r["id"]] = h
    grouped = collections.defaultdict(dict)
    for batch in pq.ParquetFile(VAL_QA).iter_batches(
        columns=["id", "imageId", "question", "answer"]
    ):
        for r in batch.to_pylist():
            h = by_id.get(r["imageId"])
            if h:
                grouped[r["question"]][h] = (r["answer"], r["id"])
    pairs = make_pairs(grouped, rng, 200)
    selected = {h for p in pairs for h in p["images"]}
    DATA.mkdir(parents=True, exist_ok=True)
    for batch in pq.ParquetFile(VAL_IMAGES).iter_batches(batch_size=32):
        for r in batch.to_pylist():
            h = by_id.get(r["id"])
            if h in selected:
                (DATA / (h + ".jpg")).write_bytes(r["image"]["bytes"])
    freeze(OUT / "fresh_test.json", pairs)
    return selected


def prepare_relations():
    graphs, _ = scene_data(read(BASE / "concept_data.json"))
    train = set(read(BASE / "concept_data.json")["train"])
    groups = collections.defaultdict(dict)
    for h in sorted(train):
        boxes = collections.defaultdict(list)
        for labels, box in graphs[h][0]:
            boxes[labels[0]].append(box)
        unique = sorted(n for n, b in boxes.items() if len(b) == 1)
        for a, b in itertools.combinations(unique, 2):
            aa, bb = boxes[a][0], boxes[b][0]
            for axis, labels in [(0, ("left of", "right of")), (1, ("above", "below"))]:
                gap = (aa[axis] + aa[axis + 2] - bb[axis] - bb[axis + 2]) / 2
                if abs(gap) < 0.12:
                    continue
                q = (
                    f"Where is the {a} relative to the {b}, measured by their centers on the "
                    + ("horizontal" if axis == 0 else "vertical")
                    + " axis?"
                )
                groups[q][h] = (labels[int(gap > 0)], h)
    return make_pairs(groups, random.Random(42017), None)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    ensure_disk_space(OUT, 2 * 1024**3, 32 * 1024**3)
    for path, expected in [
        (VAL_QA, "4704b5ef646363523faab9f6a42fb1047f35c9b6d9bbba451606c8b1e4026ac5"),
        (VAL_IMAGES, "ef0b4c8305a08c8fafabe2e0b0d03fe76446565ed8e44547f7654c549d9a5a36"),
    ]:
        if not path.is_file():
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                "lmms-lab/GQA",
                str(path.relative_to(GQA)),
                repo_type="dataset",
                revision="a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8",
                local_dir=GQA,
                token=False,
            )
        if sha(path) != expected:
            raise ValueError("Unexpected GQA validation shard: " + str(path))
    public = {
        r["image"]["rgb_sha256"] for p in (OLD / "data").glob("*.json") for r in read(p)["records"]
    }
    internal = {
        h for split in ("test", "dev") for p in read(BASE / (split + ".json")) for h in p["images"]
    }
    previous = {p.stem for p in (ROOT / "datasets/research/grounded-continuation-v1").glob("*.jpg")}
    sft = rows(ROOT / "datasets/research/budget18-en-v1/sft_multimodal_train.jsonl")
    det = rows(ROOT / "datasets/research/detection-v1/detection_train.jsonl")
    for name in ("alignment_train", "alignment_a1_train"):
        for row in rows(ROOT / "datasets/research/budget18-en-v1" / (name + ".jsonl")):
            previous.update(row["image_hashes"])
    for row in sft + det:
        previous.update(row["image_hashes"])
    seen = fresh_test(public | internal | previous)
    cache = VisionFeatureCache(
        ROOT / "cache/vision/derived_vision_v1",
        read(OLD / "protocol.json")["models"][0]["public_loading"]["cache_fingerprint"],
    )
    replay = {}
    for name, data in [("vqa", sft), ("detection", det)]:
        keep = []
        for r in data:
            if len(r["image_hashes"]) != 1 or len(r.get("messages") or []) > 1:
                continue
            h = r["image_hashes"][0]
            if h in public | internal | seen or len(r["question"]) > 700 or len(r["answer"]) > 240:
                continue
            raw = cache.path_for_hash(h)
            if not raw.is_file():
                continue
            if not (CACHE / (h + ".pt")).is_file():
                item = torch.load(raw, mmap=True, weights_only=True)
                if item["image_hash"] != h:
                    raise ValueError("Replay RGB mismatch")
                save(h, item)
            keep.append(dict(q=r["question"], image=h, answer=r["answer"], id=r["record_id"]))
        replay[name] = keep
    freeze(OUT / "replay.json", replay)
    pairs = prepare_relations()
    freeze(OUT / "relations.json", pairs)
    freeze(
        OUT / "protocol.json",
        dict(
            seed=42,
            steps=256,
            methods=["R6", "R5", "R2"],
            study="continuous-only visual inputs; no decoded concepts; teacher choice distillation on training only",
            data_revision="a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8",
            GQA_validation_sha256={p.name: sha(p) for p in (VAL_QA, VAL_IMAGES)},
            new_test_pairs=200,
            fresh_test_scope="GQA official validation, same-question opposite-answer binary subset, seed 59323",
            excluded_rgb="all local GQA training shard images, prior alignment, SFT, DET, public and primary GQA pairs",
            hashes={n: sha(OUT / n) for n in ("fresh_test.json", "replay.json", "relations.json")},
            replay={k: len(v) for k, v in replay.items()},
            relations=len(pairs),
            selection="max 0.5*dev correct + 0.5*(dev correct - dev shuffled), tie earliest",
            external="complete RealWorldQA, MMStar, detection_test64, fixed parent substitutions and scorers",
            decoding="published unconstrained greedy, 64 QA / 256 detection, same groups of 20",
            budget="one seed, 256 AdamW updates per parent, saved best/last",
        ),
    )
    print(
        "Prepared",
        len(pairs),
        "paired relations,",
        len(seen),
        "fresh test images, replay",
        {k: len(v) for k, v in replay.items()},
        flush=True,
    )


if __name__ == "__main__":
    main()
