"""Image-disjoint, counterbalanced GQA continuation from the local train shard."""

import collections
import io
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset.vision_cache import image_content_hash, ensure_disk_space
from scripts.prepare_image_grounding_v1 import sha, atomic, read, rows

BASE = ROOT / "research_results/grounded_continuation_v1"
DATA = ROOT / "datasets/research/grounded-continuation-v1"
OLD = ROOT / "research_results/image_grounding_v1"
GQA = ROOT / "datasets/research/raw/lmms-lab--GQA"
GQA_IMAGES = GQA / "train_balanced_images/train-00000-of-00021.parquet"
GQA_INSTRUCTIONS = GQA / "train_balanced_instructions/train-00000-of-00001.parquet"


def main():
    rng = random.Random(42)
    DATA.mkdir(parents=True, exist_ok=True)
    BASE.mkdir(parents=True, exist_ok=True)
    ensure_disk_space(DATA, 1024**3, 32 * 1024**3)
    paths = [GQA_IMAGES, GQA_INSTRUCTIONS]
    forbidden = set()
    for f in (OLD / "data").glob("*.json"):
        forbidden.update(r["image"]["rgb_sha256"] for r in read(f)["records"])
    for f in [
        "eval-heldout-v3/evaluation.jsonl",
        "budget18-en-v1/internal_selection_116.jsonl",
        "budget18-en-v1/alignment_validation.jsonl",
        "detection-v1/detection_validation.jsonl",
    ]:
        forbidden.update(h for r in rows(ROOT / "datasets/research" / f) for h in r["image_hashes"])
    prior = set()
    for f in [
        "budget18-en-v1/alignment_train.jsonl",
        "budget18-en-v1/alignment_a1_train.jsonl",
        "budget18-en-v1/sft_multimodal_train.jsonl",
        "detection-v1/detection_train.jsonl",
    ]:
        prior.update(h for r in rows(ROOT / "datasets/research" / f) for h in r["image_hashes"])
    image_by_id = {}
    splits = {}
    for batch in pq.ParquetFile(paths[0]).iter_batches(batch_size=32):
        for r in batch.to_pylist():
            raw = r["image"]["bytes"]
            with Image.open(io.BytesIO(raw)) as img:
                rgb = image_content_hash(img)
            if rgb in forbidden or rgb in prior:
                continue
            dest = DATA / (rgb + ".jpg")
            if not dest.exists():
                dest.write_bytes(raw)
            image_by_id[r["id"]] = rgb
            bucket = int(rgb[:8], 16) % 10
            splits[rgb] = "dev" if bucket == 0 else "test" if bucket == 1 else "train"
    grouped = collections.defaultdict(lambda: collections.defaultdict(dict))
    questions = collections.defaultdict(list)
    for b in pq.ParquetFile(paths[1]).iter_batches(
        columns=["id", "imageId", "question", "answer", "types"]
    ):
        for r in b.to_pylist():
            h = image_by_id.get(r["imageId"])
            if not h:
                continue
            q, a = r["question"], r["answer"]
            if len(a.split()) > 6:
                continue
            grouped[splits[h]][q][h] = (a, r["id"])
            questions[splits[h]].append(
                dict(q=q, answer=a, image=h, id=r["id"], kind=r["types"]["detailed"])
            )
    out = {}
    for split, groups in grouped.items():
        pairs = []
        for q, by_image in sorted(groups.items()):
            items = list(by_image.items())
            rng.shuffle(items)
            while len(items) >= 2:
                h, (a, i) = items.pop()
                j = next((k for k, (_, (v, _)) in enumerate(items) if v != a), None)
                if j is None:
                    continue
                other, (b, oi) = items.pop(j)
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
        out[split] = pairs
    # Validation/test pairs have independent images across pairs for paired resampling.
    for split in ("dev", "test"):
        used = set()
        unique = []
        for pair in out[split]:
            if used.isdisjoint(pair["images"]):
                unique.append(pair)
                used.update(pair["images"])
        out[split] = unique
    # Only statistically independent, held-out images are used for either evaluation.
    assert all(splits[h] == s for s, pairs in out.items() for p in pairs for h in p["images"])
    assert all(p["targets"][0] != p["targets"][1] for pairs in out.values() for p in pairs)
    for s, pairs in out.items():
        atomic(BASE / (s + ".json"), pairs)
    atomic(BASE / "train_qa.json", questions["train"])
    atomic(
        BASE / "data_manifest.json",
        dict(
            seed=42,
            source_sha256={str(p.relative_to(ROOT)): sha(p) for p in paths},
            shards="local lmms-lab/GQA train_balanced only",
            split_by="first 32 bits of RGB SHA modulo 10",
            exclusion="public paired sets, prior training images, internal116, caption and detection validation, heldout-v3",
            images=dict(collections.Counter(splits.values())),
            pairs={s: len(v) for s, v in out.items()},
            extra_train_qa=len(questions["train"]),
            files={
                p.name: sha(p)
                for p in BASE.glob("*.json")
                if p.stem in ("train", "dev", "test", "train_qa")
            },
        ),
    )
    print(read(BASE / "data_manifest.json"), flush=True)


if __name__ == "__main__":
    main()
