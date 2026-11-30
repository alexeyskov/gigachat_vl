"""Evaluate the locked model with genuine continuous inputs, including a new GQA split."""

import argparse
import fcntl
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from scripts.prepare_direct_grounding import OUT, DATA, RUN
from scripts.train_direct_grounding import restore_direct
from scripts.train_grounded_continuation import BASE, measure, paired_examples
from scripts.prepare_image_grounding_v1 import read, atomic, sha
from scripts.eval_grounded_continuation import run_public, generate
from scripts.cache_grounded_continuation import CACHE, DONOR, save
from src.dataset.vision_cache import image_content_hash, ensure_disk_space


def cache_fresh():
    from src.model.research_vision import build_frozen_vision

    ensure_disk_space(CACHE, 100 * 1024**2, 32 * 1024**3)
    paths = sorted(DATA.glob("*.jpg"))
    if len(paths) != 400:
        raise ValueError("Fresh, fixed 400-image test expected")
    pending = [p for p in paths if not (CACHE / (p.stem + ".pt")).exists()]
    if not pending:
        return
    model = build_frozen_vision(
        DONOR, "cuda", torch.bfloat16, preprocessing_profile="qwen_native_bounded_729"
    )
    for offset in range(0, len(pending), 8):
        ps = pending[offset : offset + 8]
        for p, raw in zip(ps, model.encode_paths(ps), strict=True):
            if image_content_hash(p) != p.stem:
                raise ValueError("Fresh RGB differs")
            save(p.stem, raw)


def swap_semantic_vectors(vectors):
    """Swap the two global and 32 local semantic slots inside each adjacent image pair."""
    batch, positions, width = vectors.shape
    if batch % 2 or positions != 66:
        raise ValueError("Expected complete adjacent pairs with 66 continuous inputs")
    foreign = vectors.reshape(-1, 2, positions, width).flip(1).reshape_as(vectors)
    mixed = vectors.clone()
    mixed[:, :2] = foreign[:, :2]
    mixed[:, 3::4] = foreign[:, 3::4]
    mixed[:, 4::4] = foreign[:, 4::4]
    return mixed


def evaluate(method):
    m = restore_direct(method)
    torch.cuda.empty_cache()
    print(
        method,
        "evaluation GPU MiB",
        int(torch.cuda.memory_allocated() / 2**20),
        "allocated,",
        int(torch.cuda.memory_reserved() / 2**20),
        "reserved",
        flush=True,
    )
    out = OUT / method
    if hasattr(m, "scene_tokens"):
        raise ValueError("Unexpected lexical image path")
    for name, p in [
        ("internal_pairs", BASE / "test.json"),
        ("fresh_pairs", OUT / "fresh_test.json"),
    ]:
        pairs = read(p)
        result = measure(m, pairs)
        atomic(out / (name + ".json"), result)
        print(method, name, result["correct"], result["shuffled"], flush=True)
    # Keep the projector and positional slots; exchange the numeric semantic slots of the two images.
    # Reversing the row in the same pair gives the complementary counterfactual.
    original = m.visual
    try:
        m.visual = lambda features: swap_semantic_vectors(original(features))
        conflict = measure(m, pairs)
    finally:
        m.visual = original
    atomic(out / "fresh_channel_ablation.json", conflict)
    probes = paired_examples(pairs[0])
    probes += [(probes[0][0], None, "")]
    checks = []
    for prompt, h, _ in probes:
        captured = {}

        def audit(module, args, kwargs):
            x = kwargs["inputs_embeds"]
            suffix = m.suffix(prompt) if h else m.text_suffix(prompt)
            right = m.embed(torch.tensor(suffix, device="cuda"))
            count = 66 if h else 0
            if x.shape[1] != count + len(suffix) or not torch.equal(x[0, count:], right):
                raise ValueError("Unexpected text or missing image at the actual model input")
            captured.update(
                image=h,
                visual_tokens=count,
                visual_input_sha256=hashlib.sha256(
                    x[0, :count].detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
                ).hexdigest()
                if h
                else None,
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                question_suffix_exact=True,
                image_derived_text_tokens=0,
            )

        hook = m.model.base.model.register_forward_pre_hook(audit, with_kwargs=True)
        try:
            pred = generate(m, [(prompt, h, "")], limit=1)[0]
        finally:
            hook.remove()
        if not captured:
            raise RuntimeError("Missing model-input hook")
        checks.append(dict(**captured, decoded=pred[0], first_id=pred[1][0]))
    if (
        len({v["prompt_sha256"] for v in checks}) != 1
        or checks[0]["visual_input_sha256"] == checks[1]["visual_input_sha256"]
    ):
        raise ValueError("The swap must keep the question and change the actual visual vectors")
    atomic(out / "input_check.json", checks)
    run_public(m, out, method, sha(RUN / method / "best.pt"), direct=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", action="store_true")
    p.add_argument("--method", choices=["R6", "R5", "R2"])
    a = p.parse_args()
    if a.cache:
        cache_fresh()
    elif a.method:
        directory = OUT / a.method
        with (directory / ".evaluation.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            artifacts = [
                directory / f"{name}.json"
                for name in (
                    "internal_pairs",
                    "fresh_pairs",
                    "fresh_channel_ablation",
                    "input_check",
                )
            ]
            for dataset in ("RealWorldQA", "MMStar", "detection_test64"):
                for condition in ("correct", "shuffled", "text_only"):
                    cell = directory / "public" / dataset / condition
                    artifacts.extend(
                        cell / filename
                        for filename in (
                            "predictions.jsonl",
                            "protocol.json",
                            "batch_replay.json",
                            "summary.json",
                        )
                    )
            if not all(path.is_file() and path.stat().st_size for path in artifacts):
                evaluate(a.method)
    else:
        p.error("Specify --cache or --method")
