"""Full-answer check for routing trials, using the pinned multiple-choice scorer."""

import argparse
from collections import defaultdict
import hashlib
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from scripts.eval_grounded_continuation import generate
from scripts.prepare_grounded_continuation import DATA, OLD
from scripts.prepare_image_grounding_v1 import atomic, read, freeze, sha, rows
from scripts.run_image_grounding_v1 import append
from scripts.train_grounded_continuation import paired_examples
from scripts.train_route_refinement import OUT, restore_routing, single_writer
from src.eval.research_benchmark_model_v1 import prepare_interleaved
from src.eval.vlm_benchmark_runtime_v1 import check_harness


def jobs(name):
    records = []
    if name in ("GQA", "GQA_fresh"):
        pool = (
            read(OUT / "splits.json")["test"]
            if name == "GQA"
            else read(ROOT / "research_results/direct_grounding_v1/fresh_test.json")
        )
        if name == "GQA_fresh":
            images = [h for p in pool for h in p["images"]]
            prior = {
                h
                for split in read(OUT / "splits.json").values()
                for p in split
                for h in p["images"]
            }
            if (
                len(images) != 400
                or len(set(images)) != 400
                or prior.intersection(images)
            ):
                raise ValueError("Fresh image pairs overlap the routing pilot")
        image_dir = (
            DATA if name == "GQA" else ROOT / "datasets/research/direct-grounding-v1"
        )
        for p in pool:
            for i, (q, h, target) in enumerate(paired_examples(p)):
                records.append(
                    dict(
                        id=p["ids"][i],
                        pair=p["ids"],
                        q=q,
                        source=h,
                        image=h,
                        path=str(image_dir / (h + ".jpg")),
                        condition="correct",
                        target=target,
                        options={chr(65 + j): v for j, v in enumerate(p["options"])},
                    )
                )
        return records
    dataset = read(OLD / "data" / (name + ".json"))["records"]
    perm = read(OLD / "permutations" / (name + ".json"))["rows"]
    ids = sorted(random.Random(42).sample(range(len(dataset)), 32))
    for i in ids:
        r = dataset[i]
        q = "".join(t["value"] for t in r["message"] if t["type"] == "text")
        if hashlib.sha256(q.encode()).hexdigest() != r["text_sha256"]:
            raise ValueError("Question template changed")
        for cond, j in (("correct", i), ("shuffled", perm[i]["target_ordinal"])):
            im = dataset[j]["image"]
            if (r["image"]["rgb_sha256"] == im["rgb_sha256"]) != (cond == "correct"):
                raise ValueError("RGB substitution mismatch")
            records.append(
                dict(
                    id=r["index"],
                    q=q,
                    image=im["rgb_sha256"],
                    path=im["path"],
                    source=r["image"]["rgb_sha256"],
                    condition=cond,
                    target=r["answer"],
                    options=r["options"],
                )
            )
    return records


def message(row):
    return [dict(type="image", value=row["path"]), dict(type="text", value=row["q"])]


def write_status():
    counts = sorted(OUT.glob("R*/*/greedy/*/summary.json"))
    lines = [
        "# Проверка масок R3 и роутера R5",
        "",
        f"Завершено {len(counts)} из 25 оценок полных ответов. Объём каждой подвыборки указан отдельно.",
        "",
        "| Метод | Ревизия | Набор | Вопросы | Верно со своей картинкой | Верно с чужой |",
        "|---|---|---|---:|---:|---:|",
    ]
    for file in counts:
        method, arm, _, name, _ = file.relative_to(OUT).parts
        r = read(file)
        lines.append(
            f"| {method} | {arm} | {name} | {r['n']} | {r['correct']} | {r['shuffled']} |"
        )
    dest = OUT / "STATUS.md"
    tmp = dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(dest)


def completed_predictions(file, work, digest):
    if not file.exists():
        return {}
    payload = file.read_bytes()
    if payload and not payload.endswith(b"\n"):
        keep = payload.rfind(b"\n") + 1
        atomic(
            file.with_name("tail_recovery.json"),
            dict(discarded_bytes=len(payload) - keep, old_sha256=sha(file)),
        )
        with file.open("rb+") as handle:
            handle.truncate(keep)
    expected = {(r["id"], r["condition"]): r for r in work}
    done = {}
    for record in rows(file):
        key = record["id"], record["condition"]
        if key in done or key not in expected or record["protocol"] != digest:
            raise ValueError("Duplicate or stale evaluation record")
        if any(record[k] != v for k, v in expected[key].items()):
            raise ValueError("Saved input differs from requested intervention")
        done[key] = record
    return done


@torch.no_grad()
def main(method, arm, fresh_only=False):
    torch.set_num_threads(3)
    check_harness()
    from vlmeval.dataset.utils.multiple_choice import extract_answer_from_item

    binding = read(OUT / method / arm / "completed.json")["sha256"]
    model = None
    # Keep complete native generations; score only after they have been saved.
    for name in ("GQA_fresh",) if fresh_only else ("GQA", "RealWorldQA", "MMStar"):
        directory = OUT / method / arm / "greedy" / name
        directory.mkdir(parents=True, exist_ok=True)
        work = jobs(name)
        freeze(
            directory / "protocol.json",
            dict(
                checkpoint=binding,
                records_sha256=hashlib.sha256(repr(work).encode()).hexdigest(),
                max_new_tokens=64,
                decoding="unrestricted greedy",
                scorer="VLMEvalKit pinned exact_matching",
                dataset=name,
                questions=len({r["id"] for r in work}),
                sample_seed=42,
            ),
        )
        digest = sha(directory / "protocol.json")
        file = directory / "predictions.jsonl"
        done = completed_predictions(file, work, digest)
        if len(done) < len(work) and model is None:
            model, loaded_sha = restore_routing(method, arm)
            if loaded_sha != binding:
                raise ValueError("Restored weights differ from this run")
        batches = defaultdict(list)
        for r in work:
            if (r["id"], r["condition"]) in done:
                continue
            if method == "R3":
                size = prepare_interleaved(model.model, message(r), 64)[
                    "prefill_tokens"
                ]
            else:
                size = len(model.suffix(r["q"])) // 16
            batches[size].append(r)
        for batch in batches.values():
            for start in range(0, len(batch), 8):
                group = batch[start : start + 8]
                if method == "R3":
                    pred = model.parent.generate_many([message(r) for r in group])
                    answers = [
                        (v["prediction"], v["generated_token_ids"]) for v in pred
                    ]
                else:
                    answers = generate(
                        model, [(r["q"], r["image"], "") for r in group], 64
                    )
                values = []
                for r, (ans, ids) in zip(group, answers, strict=True):
                    opt = extract_answer_from_item(
                        None,
                        dict(question=r["q"], prediction=ans, **r["options"]),
                        dataset_name=name,
                    )["opt"]
                    value = dict(
                        **r,
                        protocol=digest,
                        answer=ans,
                        ids=ids,
                        choice=opt,
                        score=int(opt == r["target"]),
                    )
                    values.append(value)
                    done[(r["id"], r["condition"])] = value
                append(file, values)
        if len(done) != len(work):
            raise ValueError("Incomplete predictions")
        correct = sum(r["score"] for r in done.values() if r["condition"] == "correct")
        n = len({r["id"] for r in work})
        if name in ("GQA", "GQA_fresh"):
            shuffled = sum(
                done[(next(k for k in r["pair"] if k != r["id"]), "correct")]["choice"]
                == r["target"]
                for r in work
            )
        else:
            shuffled = sum(
                r["score"] for r in done.values() if r["condition"] == "shuffled"
            )
        result = dict(
            n=n,
            correct=correct,
            shuffled=shuffled,
            checkpoint=binding,
            predictions_sha256=sha(file),
        )
        atomic(directory / "summary.json", result)
        write_status()
        print(method, arm, name, result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("method", choices=["R3", "R5"])
    p.add_argument("arm", choices=["parent", "control", "candidate", "content"])
    p.add_argument("--fresh-only", action="store_true")
    args = p.parse_args()
    with single_writer(args.method, args.arm, "fresh" if args.fresh_only else "greedy"):
        main(args.method, args.arm, args.fresh_only)
