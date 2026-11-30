"""Measure the original bridge on native cached tokens from actual SFT images."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from scripts.prepare_grounded_continuation import BASE, OLD
from scripts.prepare_image_grounding_v1 import read, rows, atomic
from src.dataset.vision_cache import VisionFeatureCache


def measure(matrices):
    pooled = torch.stack([x.float().mean(0) for x in matrices])
    across = torch.nn.functional.normalize(pooled) @ torch.nn.functional.normalize(pooled).T
    rms = torch.tensor([float(x.float().square().mean().sqrt()) for x in matrices])
    return dict(
        rms_median=float(rms.median()),
        rms_range=[float(rms.min()), float(rms.max())],
        cosine_between_image_means=float(
            across.triu(1).sum() / (len(pooled) * (len(pooled) - 1) / 2)
        ),
        common_energy_fraction=float(
            pooled.mean(0).square().sum() / pooled.square().sum(-1).mean()
        ),
    )


def main():
    torch.set_num_threads(3)
    data = rows(ROOT / "datasets/research/budget18-en-v1/sft_multimodal_train.jsonl")
    rng = random.Random(42)
    rng.shuffle(data)
    jobs = read(OLD / "protocol.json")["models"]
    cache = VisionFeatureCache(
        ROOT / "cache/vision/derived_vision_v1", jobs[0]["public_loading"]["cache_fingerprint"]
    )
    features = []
    rgb = []
    for row in data:
        h = row["image_hashes"][0]
        if h not in rgb and cache.path_for_hash(h).is_file():
            features.append(
                cache.get_many(row["image_paths"], None, read_only=True, image_hashes=[h])[0]
            )
            rgb.append(h)
        if len(features) == 64:
            break
    result = dict(sft_images=rgb, features=measure(features), methods={})
    for job in jobs:
        ck = torch.load(job["checkpoint"], map_location="cpu", mmap=True, weights_only=False)[
            "model"
        ]
        proj = torch.nn.Sequential(
            torch.nn.Linear(3584, 1536), torch.nn.GELU(), torch.nn.Linear(1536, 1536)
        )
        proj.load_state_dict(
            {k[len("projector.") :]: v for k, v in ck.items() if k.startswith("projector.")}
        )
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            result["methods"][job["method"]] = measure([proj(x.float()) for x in features])
        del ck
    atomic(BASE / "old_projector_audit.json", result)
    print(result["features"], result["methods"])


if __name__ == "__main__":
    main()
