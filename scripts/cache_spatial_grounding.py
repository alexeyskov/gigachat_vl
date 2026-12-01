"""Build a shared 4x4 + 8x8 cache from the same frozen Qwen patch grid."""

import functools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch.nn import functional as F
from scripts.cache_grounded_continuation import DONOR, pool
from scripts.prepare_direct_grounding import DATA as FRESH, OUT as PRIOR
from scripts.prepare_grounded_continuation import DATA, OLD
from scripts.prepare_image_grounding_v1 import rows, read, atomic
from scripts.train_grounded_continuation import save
from src.dataset.vision_cache import (
    VisionFeatureCache,
    image_content_hash,
    ensure_disk_space,
)

CACHE = ROOT / "cache/spatial-grounding-v2"
OUT = ROOT / "research_results/spatial_grounding_v2"
RUN = ROOT / "runs/research/spatial_grounding_v2"
DET = ROOT / "datasets/research/detection-v1"


def pack(item):
    _, h, w = item["metadata"]["image_grid_thw"]
    coarse = pool(item)
    grid = item["features"].float().reshape(h // 2, w // 2, -1).permute(2, 0, 1)
    fine = F.adaptive_avg_pool2d(grid, (8, 8)).permute(1, 2, 0).reshape(64, -1)
    result = torch.cat([coarse, fine.bfloat16()]).cpu().contiguous()
    if result.shape != (80, 3584) or not torch.isfinite(result).all():
        raise ValueError("Invalid donor grid")
    return result


@functools.lru_cache(1024)
def feature(rgb):
    return torch.load(CACHE / (rgb + ".pt"), weights_only=True)


def main():
    from src.model.research_vision import build_frozen_vision

    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    paths = {p.stem: p for d in (DATA, FRESH) for p in d.glob("*.jpg")}
    for manifest in [
        DET / "detection_train.jsonl",
        DET / "detection_validation.jsonl",
        ROOT / "datasets/research/budget18-en-v1/sft_multimodal_train.jsonl",
    ]:
        for row in rows(manifest):
            paths.update(zip(row["image_hashes"], row["image_paths"], strict=True))
    for p in (OLD / "data").glob("*.json"):
        for row in read(p)["records"]:
            im = row["image"]
            paths[im["rgb_sha256"]] = im["path"]
    for row in read(PRIOR / "replay.json")["vqa"]:
        if row["image"] not in paths:
            raise ValueError("Missing replay image")
    fingerprint = read(OLD / "protocol.json")["models"][0]["public_loading"][
        "cache_fingerprint"
    ]
    raw = VisionFeatureCache(ROOT / "cache/vision/derived_vision_v1", fingerprint)
    pending = [
        (h, p) for h, p in sorted(paths.items()) if not (CACHE / (h + ".pt")).exists()
    ]
    ensure_disk_space(CACHE, len(pending) * 580_000, 32 * 1024**3)
    encode = []
    for h, p in pending:
        if raw.path_for_hash(h).is_file():
            item = torch.load(raw.path_for_hash(h), weights_only=True, mmap=True)
            if (item["image_hash"], item["fingerprint"]) != (h, fingerprint):
                raise ValueError("Donor cache identity mismatch")
            save(CACHE / (h + ".pt"), pack(item))
        else:
            encode.append((h, p))
    if encode:
        model = build_frozen_vision(
            DONOR,
            "cuda",
            torch.bfloat16,
            preprocessing_profile="qwen_native_bounded_729",
        )
        for offset in range(0, len(encode), 12):
            batch = encode[offset : offset + 12]
            paths_in_batch = [p for h, p in batch]
            if [image_content_hash(p) for p in paths_in_batch] != [h for h, p in batch]:
                raise ValueError("Decoded RGB differs from manifest")
            for (h, _), item in zip(
                batch, model.encode_paths(paths_in_batch), strict=True
            ):
                save(CACHE / (h + ".pt"), pack(item))
            if offset % 120 == 0:
                print("Qwen cache", offset + len(batch), "/", len(encode), flush=True)
    atomic(
        OUT / "cache.json",
        dict(
            images=len(paths),
            grids=[4, 8],
            donor=str(DONOR),
            raw_fingerprint=fingerprint,
        ),
    )


if __name__ == "__main__":
    main()
