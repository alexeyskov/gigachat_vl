"""Measure R3's unchanged visual input and the masks learned during the pilot."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
from scripts.prepare_image_grounding_v1 import read, atomic, sha
from scripts.train_route_refinement import R3, OUT, RUN
from scripts.prepare_grounded_continuation import BASE, OLD
from scripts.diagnose_grounded_continuation import measure
from src.dataset.vision_cache import VisionFeatureCache


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    ref = read(BASE / "old_projector_audit.json")
    old = R3 / "best/state.pt"
    if sha(old) != read(R3 / "native_reload_proof.json")["checkpoint_sha256"]:
        raise ValueError("Invalid R3 parent")
    ck = torch.load(old, map_location="cpu", mmap=True, weights_only=False)["model"]
    projector = (
        nn.Sequential(nn.Linear(3584, 1536), nn.GELU(), nn.Linear(1536, 1536))
        .cuda()
        .eval()
    )
    projector.load_state_dict(
        {
            k.removeprefix("projector."): v
            for k, v in ck.items()
            if k.startswith("projector.")
        }
    )
    fingerprint = read(OLD / "protocol.json")["models"][0]["public_loading"][
        "cache_fingerprint"
    ]
    cache = VisionFeatureCache(ROOT / "cache/vision/derived_vision_v1", fingerprint)
    donor, projected = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for h in ref["sft_images"]:
            item = torch.load(cache.path_for_hash(h), mmap=True, weights_only=True)
            if item["image_hash"] != h or item["fingerprint"] != fingerprint:
                raise ValueError("Feature binding differs")
            x = item["features"].cuda().float()
            donor.append(x)
            projected.append(projector(x))
    result = dict(
        parent=sha(old),
        sft_images=ref["sft_images"],
        donor=measure(donor),
        projected=measure(projected),
    )
    for arm in ("candidate", "control"):
        path = RUN / "R3" / arm / "best.pt"
        ck = torch.load(path, map_location="cpu", weights_only=True)
        state = ck["delta"]
        result[arm] = dict(
            step=ck["step"],
            sha256=sha(path),
            gates=[state[f"{i}.gates"].sigmoid().tolist() for i in range(4)],
            shifts=[(0.25 * state[f"{i}.mix"].tanh()).tolist() for i in range(4)]
            if arm == "candidate"
            else [],
        )
    atomic(OUT / "mask_audit.json", result)
    print(result["donor"], result["projected"])


if __name__ == "__main__":
    main()
