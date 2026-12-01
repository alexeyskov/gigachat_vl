"""Time-bounded R3 continuous-bridge study, using real paired full generations."""

import argparse
import collections
import fcntl
import hashlib
import io
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from scripts.prepare_grounded_continuation import DATA, OLD
from scripts.prepare_image_grounding_v1 import atomic, freeze, read, rows, sha
from scripts.r3_bridge_trial import (
    DONOR_SHA,
    PARENT,
    evaluate_dataset,
)
from scripts.r3_bridge_trial import (
    restore as restore_short,
)
from scripts.train_grounded_continuation import paired_examples

NAME = "r3_long_grounding_v1"
OUT = ROOT / "research_results/continuations" / NAME
RUN = ROOT / "runs/research" / NAME
IMAGES = ROOT / "datasets/research" / NAME
ARMS = ("response", "anchored", "residual")
SOURCES = ROOT / "research_results/continuations/r3_projector_transfer_v1/sources.json"
PUBLIC = ("RealWorldQA", "MMStar")
SEED = 42


@contextmanager
def lock(name):
    RUN.mkdir(exist_ok=True, parents=True)
    with (RUN / ("." + name + ".lock")).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def setup():
    OUT.mkdir(exist_ok=True, parents=True)
    with lock("setup"):
        # A restart retains the original deadline, including time spent on validation.
        if not (OUT / "budget.json").is_file():
            started = time.time()
            atomic(
                OUT / "budget.json",
                dict(
                    started=started,
                    train_end=started + 8.5 * 3600,
                    extra_end=started + 10.75 * 3600,
                    deadline=started + 11.75 * 3600,
                    units="UTC epoch seconds; all GPU work must stop at deadline",
                ),
            )
        freeze(
            OUT / "protocol.json",
            dict(
                seed=SEED,
                base=PARENT,
                bridge=DONOR_SHA,
                arms=list(ARMS),
                lr={"response": 1e-5, "anchored": 1e-5, "residual": 0.00015},
                anchor_weight={"response": 0, "anchored": 1.0, "residual": 0.0},
                train="matched deterministic multichoice GQA, scene relations, and open QA; letter conditional on native Answer: prefix; per-image foil margin; correct response and EOS",
                residual="zero-initialized rank-32 residual on continuous vision tokens, donor vision and LLM frozen",
                selection="full greedy dev correct and correct-shuffled; candidates must strictly improve both versus donor, rank by their sum, then correct; donor wins ties; single choice before viewing heldout",
                diagnostics="question strings and option order identical across each pair of images; RGB-separated new GQA dev and test",
                dev_pairs=64,
                test_pairs=160,
                final=["GQA_new", "RealWorldQA", "MMStar"],
                generation="native greedy max_new_tokens=64, same pinned scorer, seed 42 cluster bootstrap",
                sources=sha(SOURCES),
                reserve_gib=32,
            ),
        )


def public_inputs(name):
    bindings = read(SOURCES)["public"][name]
    dataset = read(OLD / "data" / (name + ".json"))
    permutation = OLD / "permutations" / (name + ".json")
    if (
        dataset["source_sha256"] != bindings["source_sha256"]
        or sha(permutation) != bindings["substitution_sha256"]
    ):
        raise ValueError(f"Frozen public data or image substitution changed for {name}")
    ds = dataset["records"]
    perm = read(permutation)["rows"]
    result = []
    for i, r in enumerate(ds):
        text = "".join(t["value"] for t in r["message"] if t["type"] == "text")
        assert hashlib.sha256(text.encode()).hexdigest() == r["text_sha256"]
        for condition, j in (("correct", i), ("shuffled", perm[i]["target_ordinal"])):
            im = ds[j]["image"]
            assert (condition == "correct") == (
                im["rgb_sha256"] == r["image"]["rgb_sha256"]
            )
            result.append(
                dict(
                    id=r["index"],
                    q=text,
                    image=im["rgb_sha256"],
                    path=im["path"],
                    source=r["image"]["rgb_sha256"],
                    condition=condition,
                    target=r["answer"],
                    options=r["options"],
                )
            )
    assert len(result) == 2 * {"RealWorldQA": 765, "MMStar": 1500}[name]
    return result


def prepare_data():
    import pyarrow.parquet as pq
    from PIL import Image

    from scripts.prepare_direct_grounding import VAL_IMAGES, VAL_QA, make_pairs
    from src.dataset.vision_cache import ensure_disk_space, image_content_hash

    with lock("data"):
        if (OUT / "data_ready.json").is_file():
            if sha(OUT / "pairs.json") != read(OUT / "data_ready.json")["pairs_sha256"]:
                raise ValueError("Frozen new GQA validation/test pairs changed")
            return
        IMAGES.mkdir(exist_ok=True, parents=True)
        ensure_disk_space(IMAGES, 1 * 2**30, 32 * 2**30)
        forbidden = {p.stem for p in DATA.glob("*.jpg")}
        forbidden.update(
            p.stem
            for p in (ROOT / "datasets/research/direct-grounding-v1").glob("*.jpg")
        )
        for file in (OLD / "data").glob("*.json"):
            forbidden.update(r["image"]["rgb_sha256"] for r in read(file)["records"])
        for rel in (
            "detection-v1/detection_train",
            "detection-v1/detection_validation",
            "budget18-en-v1/alignment_train",
            "budget18-en-v1/alignment_a1_train",
            "budget18-en-v1/sft_multimodal_train",
            "budget18-en-v1/internal_selection_116",
        ):
            forbidden.update(
                h
                for r in rows(ROOT / "datasets/research" / (rel + ".jsonl"))
                for h in r["image_hashes"]
            )
        expected = read(SOURCES)["GQA_validation_shards"]
        assert all(sha(p) == expected[p.name] for p in (VAL_QA, VAL_IMAGES))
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
        pairs = make_pairs(grouped, random.Random(240315), 224)
        targets = {h for p in pairs for h in p["images"]}
        assert len(targets) == 448 and targets.isdisjoint(forbidden)
        for batch in pq.ParquetFile(VAL_IMAGES).iter_batches(batch_size=32):
            for r in batch.to_pylist():
                h = by_id.get(r["id"])
                if h in targets:
                    f = IMAGES / (h + ".jpg")
                    f.write_bytes(r["image"]["bytes"])
                    assert image_content_hash(f) == h
        freeze(OUT / "pairs.json", dict(dev=pairs[:64], test=pairs[64:]))
        atomic(
            OUT / "data_ready.json",
            dict(
                pairs_sha256=sha(OUT / "pairs.json"),
                excluded_rgb=len(forbidden),
                dev_images=128,
                test_images=320,
                prior_overlap=0,
                public_sizes=[765, 1500],
            ),
        )


def gqa_inputs(split):
    records = []
    for pair in read(OUT / "pairs.json")[split]:
        for i, (q, h, target) in enumerate(paired_examples(pair)):
            records.append(
                dict(
                    id=pair["ids"][i],
                    pair=pair["ids"],
                    q=q,
                    image=h,
                    source=h,
                    path=str(IMAGES / (h + ".jpg")),
                    condition="correct",
                    target=target,
                    options={chr(65 + j): v for j, v in enumerate(pair["options"])},
                )
            )
    return records


def score_pairs(work, responses):
    by = {(r["id"], r["condition"]): r for r in responses}
    result = []
    for row in work:
        if row["condition"] != "correct":
            continue
        a = by[row["id"], "correct"]
        if "pair" in row:
            b = by[next(i for i in row["pair"] if i != row["id"]), "correct"]
            group = "|".join(sorted(row["pair"]))
        else:
            b = by[row["id"], "shuffled"]
            group = row["source"]
        assert (
            a["q"] == b["q"]
            and a["image"] != b["image"]
            and a["prompt_sha256"] == b["prompt_sha256"]
        )
        result.append(
            dict(
                id=row["id"],
                cluster=group,
                correct=int(a["choice"] == row["target"]),
                shuffled=int(b["choice"] == row["target"]),
                own_choice=a["choice"],
                shuffled_choice=b["choice"],
                target=row["target"],
                image=a["image"],
                other_image=b["image"],
            )
        )
    return result


def eval_set(model, arm, digest, name, work, folder):
    folder.mkdir(exist_ok=True, parents=True)
    input_digest = hashlib.sha256(repr(work).encode()).hexdigest()
    reference = OUT / "heldout" / "transfer" / name / "protocol.json"
    if (
        arm != "transfer"
        and reference.exists()
        and read(reference)["inputs"] != input_digest
    ):
        raise ValueError(f"Candidate and control inputs differ on {name}")
    freeze(
        folder / "protocol.json",
        dict(
            arm=arm,
            weights=digest,
            trial=sha(OUT / "protocol.json"),
            name=name,
            inputs=input_digest,
        ),
    )
    responses = evaluate_dataset(model, name, work, folder, fixed_vision_tokens=66)
    scored = score_pairs(work, responses.values())
    correct = sum(r["correct"] for r in scored)
    shuffled = sum(r["shuffled"] for r in scored)
    result = dict(
        n=len(scored),
        correct=correct,
        shuffled=shuffled,
        gain=correct - shuffled,
        predictions_sha256=sha(folder / "predictions.jsonl"),
        weights=digest,
    )
    atomic(folder / "summary.json", result)
    print(arm, name, result, flush=True)
    return result


def evaluate(arm):
    from src.eval.vlm_benchmark_runtime_v1 import check_harness

    # A second supervisor may require a finished reference after the standalone worker exits.
    # Bind all three completed artifacts before skipping model construction.
    names = ("RealWorldQA", "MMStar", "GQA_new")
    expected = DONOR_SHA if arm == "transfer" else None
    if expected and all(
        (OUT / "heldout" / arm / name / "summary.json").is_file() for name in names
    ):
        for name in names:
            directory = OUT / "heldout" / arm / name
            summary = read(directory / "summary.json")
            spec = read(directory / "protocol.json")
            count = {"RealWorldQA": 765, "MMStar": 1500, "GQA_new": 320}[name]
            if (
                summary["weights"] != expected
                or summary["n"] != count
                or spec["trial"] != sha(OUT / "protocol.json")
                or sha(directory / "predictions.jsonl") != summary["predictions_sha256"]
            ):
                raise ValueError(
                    "Previously completed reference no longer matches its proof"
                )
        print("Reusing the three verified reference evaluations", flush=True)
        return
    check_harness()
    if arm == "transfer":
        model, digest = restore_short("transfer")
    else:
        from scripts.train_r3_long_trial import selected_model

        model, digest = selected_model(arm)
        if arm == "third":
            # Only publish the third additional delta if its secondary evaluation is actually started.
            selected = read(OUT / "selection.json")["ranking"][2]
            path = RUN / selected / "best.pt"
            with lock("publication"):
                manifest = read(OUT / "weights.json")
                manifest[str(path.relative_to(ROOT))] = {
                    "sha256": digest,
                    "bytes": path.stat().st_size,
                }
                atomic(OUT / "weights.json", manifest)
    for name in (
        ("RealWorldQA", "MMStar", "GQA_new")
        if arm == "transfer"
        else ("GQA_new", "RealWorldQA", "MMStar")
    ):
        if name in PUBLIC:
            work = public_inputs(name)
        else:
            prepare_data()
            work = gqa_inputs("test")
        eval_set(model, arm, digest, name, work, OUT / "heldout" / arm / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "task", choices=["data", "transfer", "train", "finalist", "runner_up"]
    )
    task = parser.parse_args().task
    setup()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    if task == "data":
        prepare_data()
    elif task == "train":
        with lock("train"):
            from scripts.train_r3_long_trial import main

            main()
    else:
        with lock(task):
            evaluate(task)
        # The optional secondary phase can cover every trained recipe within the paid window.
        if (
            task == "runner_up"
            and time.time() < read(OUT / "budget.json")["started"] + 10 * 3600
        ):
            import gc

            gc.collect()
            torch.cuda.empty_cache()
            with lock("third"):
                evaluate("third")
            if time.time() < read(OUT / "budget.json")["started"] + 10 * 3600:
                # All three adapters share the identical text-only backbone.
                gc.collect()
                torch.cuda.empty_cache()
                from scripts.r3_long_text_control import run as text_control

                with lock("text_only"):
                    text_control()
                if time.time() < read(OUT / "budget.json")["started"] + 10 * 3600:
                    from scripts.r3_long_shuffle_control import run as second_shuffle

                    gc.collect()
                    torch.cuda.empty_cache()
                    with lock("second_shuffle"):
                        second_shuffle()
