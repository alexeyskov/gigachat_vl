"""Pool the frozen donor's spatial grid into 16 tokens, shared by all continuations."""

import os
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_grounded_continuation import BASE, DATA, OLD
from scripts.prepare_image_grounding_v1 import atomic, read
from src.dataset.vision_cache import ensure_disk_space

CACHE = ROOT / "cache/grounded-continuation-v1"
DONOR = (
    ROOT / "models/research-vision-derived/qwen25vision-cc594898137f460bfe9f0759e9844b3ce807cfb5"
)


def pool(item):
    x = item["features"]
    t, h, w = item["metadata"]["image_grid_thw"]
    if t != 1 or (h // 2) * (w // 2) != len(x):
        raise ValueError("Invalid spatial metadata")
    grid = x.float().reshape(h // 2, w // 2, -1).permute(2, 0, 1)
    return (
        F.adaptive_avg_pool2d(grid, (4, 4)).permute(1, 2, 0).reshape(16, -1).contiguous().bfloat16()
    )


def save(rgb, item):
    result = pool(item)
    if result.shape != (16, 3584) or not torch.isfinite(result).all():
        raise ValueError("Invalid pooled tokens")
    dest = CACHE / (rgb + ".pt")
    temp = dest.with_suffix(f".{os.getpid()}.tmp")
    torch.save(result.cpu(), temp)
    os.replace(temp, dest)


def main():
    from src.model.research_vision import build_frozen_vision
    from src.dataset.vision_cache import image_content_hash

    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    ensure_disk_space(CACHE, 2 * 1024**3, 32 * 1024**3)
    paths = sorted(DATA.glob("*.jpg"))
    assert paths
    model = build_frozen_vision(
        DONOR, "cuda", torch.bfloat16, preprocessing_profile="qwen_native_bounded_729"
    )
    remaining = [p for p in paths if not (CACHE / (p.stem + ".pt")).exists()]
    print("Encoding", len(remaining), "training-source images", flush=True)
    for i in range(0, len(remaining), 12):
        group = remaining[i : i + 12]
        assert all(image_content_hash(p) == p.stem for p in group)
        for p, item in zip(group, model.encode_paths(group), strict=True):
            save(p.stem, item)
        if i % 120 == 0:
            print("encoded", i + len(group), "/", len(remaining), flush=True)
    for name in ("RealWorldQA", "MMStar", "detection_test64"):
        for r in read(OLD / "data" / (name + ".json"))["records"]:
            image = r["image"]
            h = image["rgb_sha256"]
            if not (CACHE / (h + ".pt")).exists():
                item = torch.load(image["cache_path"], weights_only=True, mmap=True)
                assert item["image_hash"] == h and item["checksum"] == image["feature_checksum"]
                save(h, item)
    atomic(
        BASE / "features_ready.json",
        dict(
            train_source_images=len(paths),
            spatial_pool=[4, 4],
            dim=3584,
            donor=str(DONOR),
            shared_with_all_three=True,
        ),
    )
    print("features complete", flush=True)


if __name__ == "__main__":
    main()
