"""GPU trial of a continuous R5 vision bridge on the frozen Giga R3."""

import argparse
import fcntl
import os
import random
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from scripts.eval_route_refinement import completed_predictions, jobs, message
from scripts.prepare_image_grounding_v1 import freeze, read, sha
from scripts.run_image_grounding_v1 import append
from scripts.train_grounded_continuation import BASE
from scripts.train_route_refinement import NativeR3, disjoint
from src.dataset.vision_cache import image_content_hash
from src.eval.research_benchmark_model_v1 import prepare_interleaved
from src.eval.vlm_benchmark_runtime_v1 import check_harness

NAME = "r3_projector_transfer_v1"
OUT = ROOT / "research_results/continuations" / NAME
RUN = ROOT / "runs/research" / NAME
PARENT = "81e074a6f3d0552f92d3084453443c6474d5a82766cd4bd63b5d651a7c5580ec"
DONOR = ROOT / "runs/research/spatial_grounding_v2/R5/best.pt"
DONOR_SHA = "6add3597e79fc309ccc9cc5dfcb6d71686c65c33861e75c7858fedbd6bd97d19"
DATASETS = ("GQA_fresh", "RealWorldQA", "MMStar")
STEPS = 64


@contextmanager
def lock(task):
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / ("." + task + ".lock")).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    with lock("prepare"):
        old = ROOT / "research_results/image_grounding_v1"
        gqa = ROOT / "research_results/direct_grounding_v1"
        source = read(gqa / "protocol.json")
        freeze(
            OUT / "sources.json",
            {
                "scorer": read(old / "protocol.json")["harness"],
                "GQA_revision": source["data_revision"],
                "GQA_validation_shards": source["GQA_validation_sha256"],
                "GQA_fresh_pairs_sha256": sha(gqa / "fresh_test.json"),
                "public": {
                    name: {
                        "source_sha256": read(old / "data" / (name + ".json"))[
                            "source_sha256"
                        ],
                        "substitution_sha256": sha(
                            old / "permutations" / (name + ".json")
                        ),
                    }
                    for name in ("RealWorldQA", "MMStar")
                },
            },
        )
        freeze(
            OUT / "selection_protocol.json",
            {
                "source": "dev only; native first token often starts with Answer",
                "candidates": "first-token dev winner and final checkpoint",
                "decoding": "native full greedy max_new_tokens=64",
                "criterion": "maximize valid-dev correct minus shuffled count, then correct, then earliest step",
                "seed": 42,
            },
        )
        if (OUT / "protocol.json").exists():
            protocol = read(OUT / "protocol.json")
            if (
                sha(OUT / "splits.json") != protocol["splits"]
                or sha(OUT / "test_inputs.json") != protocol["inputs"]
            ):
                raise ValueError("Frozen RGB splits or evaluation prompts changed")
            return
        test = {name: jobs(name) for name in DATASETS}
        excluded = {
            r[k] for work in test.values() for r in work for k in ("source", "image")
        }
        splits = {}
        for split, limit in (("dev", 24), ("train", STEPS)):
            pool = [
                p
                for p in read(BASE / (split + ".json"))
                if excluded.isdisjoint(p["images"])
            ]
            random.Random(42).shuffle(pool)
            splits[split] = disjoint(pool, limit)
            excluded.update(h for p in splits[split] for h in p["images"])
        freeze(OUT / "splits.json", splits)
        freeze(OUT / "test_inputs.json", test)
        freeze(
            OUT / "protocol.json",
            {
                "parent": PARENT,
                "vision_donor": DONOR_SHA,
                "seed": 42,
                "steps": STEPS,
                "pairs_per_step": 1,
                "lr": 0.00012,
                "validation": [16, 32, 48, 64],
                "training": "same prompt on two images; CE of gold letter plus 0.35 softplus(1-gold+foil); frozen LLM, R3 mask and blocks, donor encoder and recognizer",
                "selection": "among trained steps: dev first-token correct-shuffled, then correct, earliest tie",
                "outcome": "full greedy accuracy and correct-shuffled; resample GQA pairs and public source images, 10000 iterations",
                "inputs": sha(OUT / "test_inputs.json"),
                "splits": sha(OUT / "splits.json"),
                "datasets": list(DATASETS),
                "max_new_tokens": 64,
            },
        )


def restore(arm):
    model = NativeR3()
    if model.binding != PARENT:
        raise ValueError("R3 checkpoint changed")
    if arm == "native":
        return model, PARENT
    from scripts.r3_spatial_adapter import install_adapter

    install_adapter(model)
    if arm == "transfer":
        return model, DONOR_SHA
    proof = read(OUT / "training.json")
    if proof.get("selection_protocol") != sha(OUT / "selection_protocol.json"):
        raise ValueError("Trained checkpoint requires full-answer dev selection")
    path = RUN / "best.pt"
    if sha(path) != proof["sha256"]:
        raise ValueError("Trained delta changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["protocol"] != sha(OUT / "protocol.json")
        or state["step"] != proof["step"]
    ):
        raise ValueError("Wrong training protocol")
    model.model.projector.restore_delta(state["delta"])
    return model, proof["sha256"]


@torch.no_grad()
def evaluate_dataset(model, name, work, dest, fixed_vision_tokens=None):
    from vlmeval.dataset.utils.multiple_choice import extract_answer_from_item

    tag = sha(dest / "protocol.json")
    file = dest / "predictions.jsonl"
    done = completed_predictions(file, work, tag)
    batches = defaultdict(list)
    for r in work:
        if (r["id"], r["condition"]) in done:
            continue
        if image_content_hash(r["path"]) != r["image"]:
            raise ValueError("Unexpected image content for " + str(r["id"]))
        if fixed_vision_tokens is None:
            length = prepare_interleaved(model.model, message(r), 64)["prefill_tokens"]
        else:
            marker = "[BENCHMARK_IMAGE_0]"
            prompt = model.tok.apply_chat_template(
                [{"role": "user", "content": marker + "\n" + r["q"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            before, after = prompt.split(marker)
            length = (
                sum(
                    len(model.tok.encode(s, add_special_tokens=False))
                    for s in (before, after)
                )
                + fixed_vision_tokens
            )
        batches[length].append(r)
    for batch in batches.values():
        for start in range(0, len(batch), 8):
            group = batch[start : start + 8]
            decoded = model.parent.generate_many([message(r) for r in group])
            values = []
            for r, pred in zip(group, decoded, strict=True):
                if fixed_vision_tokens is not None and pred["visual_token_counts"] != [
                    fixed_vision_tokens
                ]:
                    raise ValueError("Unexpected visual prefix length")
                opt = extract_answer_from_item(
                    None,
                    dict(
                        question=r["q"],
                        prediction=pred["prediction"],
                        **r["options"],
                    ),
                    dataset_name=name,
                )["opt"]
                values.append(
                    dict(
                        **r,
                        protocol=tag,
                        answer=pred["prediction"],
                        ids=pred["generated_token_ids"],
                        choice=opt,
                        score=int(opt == r["target"]),
                        visual_tokens=pred["visual_token_counts"],
                        prompt_sha256=pred["prompt_sha256"],
                    )
                )
            append(file, values)
    complete = completed_predictions(file, work, tag)
    if len(complete) != len(work):
        raise ValueError("Incomplete predictions")
    return complete


@torch.no_grad()
def evaluate(arm):
    check_harness()

    model, digest = restore(arm)
    worklists = read(OUT / "test_inputs.json")
    for name, work in worklists.items():
        dest = OUT / arm / name
        dest.mkdir(parents=True, exist_ok=True)
        freeze(
            dest / "protocol.json",
            {
                "arm": arm,
                "parent": PARENT,
                "weights": digest,
                "trial": sha(OUT / "protocol.json"),
                "dataset": name,
                "scorer": "VLMEvalKit exact_matching",
            },
        )
        complete = evaluate_dataset(model, name, work, dest)
        from scripts.report_r3_bridge_trial import status

        status(ROOT)
        print(arm, name, len(complete), flush=True)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument(
        "task",
        choices=["native", "transfer", "train", "select", "trained", "check-donor"],
    )
    task = p.parse_args().task
    torch.set_num_threads(3)
    torch.manual_seed(42)
    prepare()
    with lock(task):
        if task == "train":
            from scripts.r3_spatial_adapter import train

            train()
        elif task == "check-donor":
            from scripts.r3_spatial_adapter import check_donor

            check_donor()
        elif task == "select":
            from scripts.r3_spatial_adapter import select_generation

            with lock("train"):
                select_generation()
        else:
            evaluate(task)


if __name__ == "__main__":
    main()
