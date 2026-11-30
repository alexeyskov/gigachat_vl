"""Train-only lexical supervision for the visual bridge from GQA and PixMo captions."""

import collections
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pyarrow.parquet as pq
import torch
from PIL import Image
from scripts.prepare_grounded_continuation import GQA_IMAGES, GQA_INSTRUCTIONS, DATA, BASE, OLD
from scripts.cache_grounded_continuation import CACHE, save
from scripts.prepare_image_grounding_v1 import read, sha, rows, atomic
from src.dataset.vision_cache import image_content_hash, VisionFeatureCache

SKIP = {
    "he",
    "she",
    "they",
    "it",
    "object",
    "thing",
    "stuff",
    "place",
    "scene",
    "_",
    "which",
    "what",
    "no",
    "yes",
    "right",
    "left",
    "something",
    "someone",
    "other",
    "there",
    "this",
    "top",
    "bottom",
    "front",
    "back",
    "here",
    "part",
    "side",
    "area",
}


def collect():
    by_id = {}
    for batch in pq.ParquetFile(GQA_IMAGES).iter_batches(batch_size=64):
        for r in batch.to_pylist():
            with Image.open(io.BytesIO(r["image"]["bytes"])) as img:
                h = image_content_hash(img)
            if (DATA / (h + ".jpg")).is_file():
                by_id[r["id"]] = h
    labels = collections.defaultdict(set)
    for batch in pq.ParquetFile(GQA_INSTRUCTIONS).iter_batches(
        columns=["imageId", "question", "answer", "semantic"]
    ):
        for r in batch.to_pylist():
            h = by_id.get(r["imageId"])
            if not h:
                continue
            tags = labels[h]
            noun = None
            for s in r["semantic"]:
                op, arg = s["operation"], s["argument"]
                match = re.match(r"^(.+?) \([0-9, ]+\)", arg)
                if op == "select":
                    noun = match[1] if match else None
                    if noun and noun not in SKIP:
                        tags.add(noun)
                if op == "relate":
                    noun = match[1].split(",")[0] if match else None
                    if noun and noun not in SKIP:
                        tags.add(noun)
                if op.startswith("filter ") and noun and noun not in SKIP and arg not in SKIP:
                    tags.add(arg + " " + noun)
            last = r["semantic"][-1]
            a = r["answer"]
            if (
                last["operation"] == "query"
                and last["argument"] in ("name", "location", "weather", "place", "sport")
                and a not in SKIP
            ):
                tags.add(a)
            if (
                noun
                and noun not in SKIP
                and (
                    last["operation"] == "query"
                    and last["argument"] in ("color", "material")
                    or last["operation"] in ("choose color", "choose material")
                )
            ):
                tags.add(a + " " + noun)
            if r["question"] in (
                "Which place is it?",
                "Which room is it?",
                "What animal is it?",
                "How is the weather?",
            ):
                tags.add(a)
    training = {r["image"] for r in read(BASE / "train_qa.json")}
    dev = {h for p in read(BASE / "dev.json") for h in p["images"]}
    count = collections.Counter(word for h in training for word in labels[h])
    vocab = sorted(
        w
        for w, n in count.items()
        if n >= 7 and w not in SKIP and re.fullmatch(r"[a-z][a-z -]{1,35}", w)
    )
    allowed = set(vocab)
    labels = {h: sorted(tags & allowed) for h, tags in labels.items() if h in training or h in dev}
    # Additional real captions supervise only the training concepts. Ignore unknown/absent labels in the text.
    capfile = ROOT / "datasets/research/budget18-en-v1/alignment_train.jsonl"
    caps = rows(capfile)
    cache = VisionFeatureCache(
        ROOT / "cache/vision/derived_vision_v1",
        read(OLD / "protocol.json")["models"][0]["public_loading"]["cache_fingerprint"],
    )
    plural = {w: w for w in vocab}
    plural.update({w + "s": w for w in vocab})
    plural.update({w[:-1] + "ies": w for w in vocab if w.endswith("y")})
    captrain = []
    forbid = {
        r["image"]["rgb_sha256"] for d in (OLD / "data").glob("*.json") for r in read(d)["records"]
    }
    for r in caps:
        h = r["image_hashes"][0]
        if h in labels or h in forbid or not cache.path_for_hash(h).exists():
            continue
        tokens = re.findall(r"[a-z]+", r["answer"].lower())
        phrases = tokens + [" ".join(v) for v in zip(tokens, tokens[1:])]
        tags = sorted({plural[p] for p in phrases if p in plural})
        if len(tags) < 2:
            continue
        if not (CACHE / (h + ".pt")).exists():
            item = torch.load(cache.path_for_hash(h), weights_only=True, mmap=True)
            assert item["image_hash"] == h
            save(h, item)
        captrain.append(h)
        labels[h] = tags
    atomic(
        BASE / "concept_data.json",
        dict(
            vocab=vocab,
            train=sorted(training),
            dev=sorted(dev),
            captions=captrain,
            labels=labels,
            caption_source_sha=sha(capfile),
        ),
    )
    print(
        "concepts",
        len(vocab),
        "train",
        len(training),
        "dev",
        len(dev),
        "captions",
        len(captrain),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    collect()
