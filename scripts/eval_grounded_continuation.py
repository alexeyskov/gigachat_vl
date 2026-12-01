"""Unrestricted greedy paired public evaluation of selected continuation weights."""

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_grounded_continuation import BASE, OLD, RUN, read, sha, atomic
from scripts.train_semantic_continuation import SemanticModel, restore
from scripts.run_image_grounding_v1 import journal, append
from scripts.prepare_image_grounding_v1 import freeze
import torch
from torch.nn import functional as F


@torch.no_grad()
def generate(model, examples, limit=64):
    outputs, cache, mask = model.batch(examples, generation_state=True)
    tokens = torch.stack([v[0].argmax() for v in outputs])
    generated = [[int(t)] for t in tokens]
    stops = {2, model.end}
    for _ in range(1, limit):
        if all(ids[-1] in stops for ids in generated):
            break
        pos = mask.long().sum(-1, keepdim=True)
        mask = F.pad(mask, (0, 1), value=True)
        valid = torch.ones_like(tokens[:, None], dtype=torch.bool)
        model.set_mask(torch.zeros_like(valid), valid)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.model.base.model(
                input_ids=tokens[:, None],
                position_ids=pos,
                attention_mask=mask,
                past_key_values=cache,
                use_cache=True,
            ).last_hidden_state
            tokens = model.model.base.lm_head(h[:, 0]).argmax(-1)
        for ids, t in zip(generated, tokens.tolist()):
            if ids[-1] not in stops:
                ids.append(t)
    return [(model.tok.decode(ids, skip_special_tokens=True).strip(), ids) for ids in generated]


def evaluate_paths(model, folder):
    from scripts.train_grounded_continuation import measure

    pairs = read(BASE / "test.json")
    foreign = {h: p["images"][1 - i] for p in pairs for i, h in enumerate(p["images"])}
    original = model.scene_tokens
    result = {}
    try:
        # Each RGB occurs once, so the same swap also yields the reverse condition.
        model.scene_tokens = lambda h: original(foreign[h])
        result["opposed"] = measure(model, pairs)
        model.scene_tokens = lambda h: []
        result["without_concepts"] = measure(model, pairs)
    finally:
        model.scene_tokens = original
    atomic(folder / "semantic/branch_ablation.json", result)


@torch.no_grad()
def audit_bridge(model):
    from scripts.cache_grounded_continuation import pool
    from scripts.diagnose_grounded_continuation import measure
    from src.dataset.vision_cache import VisionFeatureCache

    audit = read(BASE / "old_projector_audit.json")
    fingerprint = read(OLD / "protocol.json")["models"][0]["public_loading"]["cache_fingerprint"]
    cache = VisionFeatureCache(ROOT / "cache/vision/derived_vision_v1", fingerprint)
    inputs = []
    for rgb in audit["sft_images"]:
        item = torch.load(cache.path_for_hash(rgb), weights_only=True, mmap=True)
        assert item["image_hash"] == rgb
        inputs.append(pool(item))
    features = torch.stack(inputs).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        parent_output = model.projector(features)
    return features, dict(rgb_sha256=audit["sft_images"], pooled_parent=measure(parent_output))


def run(method):
    model = SemanticModel(method)
    folder = BASE / method
    checkpoint = RUN / method / "selected.pt"
    features, audit = audit_bridge(model)
    restore(model, checkpoint)
    from scripts.diagnose_grounded_continuation import measure

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        audit["pooled_retrained"] = measure(model.visual(features))
    atomic(folder / "semantic/bridge_audit.json", audit)
    binding = sha(checkpoint)
    assert read(folder / "selection.json")["sha256"] == binding
    evaluate_paths(model, folder)
    run_public(model, folder, method, binding)


def run_public(model, folder, method, binding, *, direct=False, preprocessing=None, status_callback=None):
    from src.eval.vlm_benchmark_runtime_v1 import check_harness

    check_harness()
    from vlmeval.dataset.utils.multiple_choice import extract_answer_from_item
    from src.eval.research_detection_v1 import score_record, aggregate

    for name in ("RealWorldQA", "MMStar", "detection_test64"):
        detection = name == "detection_test64"
        limit = 256 if detection else 64
        data_file = OLD / "data" / (name + ".json")
        map_file = OLD / "permutations" / (name + ".json")
        records = read(data_file)["records"]
        perm = read(map_file)["rows"]
        for condition in ("correct", "shuffled", "text_only"):
            directory = folder / "public" / name / condition
            directory.mkdir(parents=True, exist_ok=True)
            freeze(
                directory / "protocol.json",
                dict(
                    method=method,
                    weights=binding,
                    parent=model.binding,
                    data_sha256=sha(data_file),
                    permutation_sha256=sha(map_file),
                    condition=condition,
                    batch_order="sort all questions by native suffix length and ordinal; fixed batches of 20",
                    decoder=f"greedy full vocabulary {limit}, native eos 2/128001",
                    scorer="positive-query F1@IoU0.5"
                    if detection
                    else "pinned VLMEvalKit exact_matching",
                    preprocessing=preprocessing or ("66 continuous image tokens; zero image-derived text; frozen Qwen merger"
                    if direct
                    else "frozen Qwen spatial merger; 4x4 average; semantic head and centered normalized MLP; suffix attention LoRA"),
                ),
            )
            protocol = sha(directory / "protocol.json")
            answers = directory / "predictions.jsonl"
            done = journal(answers, records, protocol)
            jobs = []
            for i, (r, p) in enumerate(zip(records, perm, strict=True)):
                text = (
                    r["question"]
                    if detection
                    else "".join(m["value"] for m in r["message"] if m["type"] == "text")
                )
                if hashlib.sha256(text.encode()).hexdigest() != r["text_sha256"]:
                    raise ValueError(
                        "Public question or option order differs from the frozen source"
                    )
                h = (
                    records[p["target_ordinal"]]["image"]["rgb_sha256"]
                    if condition == "shuffled"
                    else r["image"]["rgb_sha256"]
                )
                if condition == "text_only":
                    h = None
                if condition == "shuffled" and h == r["image"]["rgb_sha256"]:
                    raise ValueError("RGB fixed point")
                jobs.append((i, (text, h, "")))
            jobs.sort(key=lambda x: (len(model.suffix(x[1][0])), x[0]))
            for offset in range(0, len(jobs), 20):
                batch = jobs[offset : offset + 20]
                needs_probe = offset == 0 and not (directory / "batch_replay.json").is_file()
                if all(i in done for i, _ in batch) and not needs_probe:
                    continue
                pred = generate(model, [example for _, example in batch], limit)
                values = []
                for (i, (_, h, _)), (answer, ids), prefill in zip(
                    batch, pred, model.last_prefill, strict=True
                ):
                    if direct and (
                        prefill["visual_tokens"] != (0 if condition == "text_only" else 66)
                        or prefill["image_derived_text_tokens"] != 0
                    ):
                        raise ValueError("Direct model used unexpected token modalities")
                    r = records[i]
                    value = dict(
                        ordinal=i,
                        index=r["index"],
                        protocol_sha256=protocol,
                        prediction=answer,
                        generated_token_ids=ids,
                        source_image=r["image"]["rgb_sha256"],
                        input_image=h,
                        text_sha256=r["text_sha256"],
                        **prefill,
                    )
                    if detection:
                        value["detection_score"] = score_record(r["record"], answer)
                    else:
                        item = dict(question=r["question"], prediction=answer, **r["options"])
                        choice = extract_answer_from_item(None, item, dataset_name=name)["opt"]
                        value.update(
                            choice=choice, score=int(choice == r["answer"]), target=r["answer"]
                        )
                    if i in done and done[i] != value:
                        raise ValueError("Recovered partial batch failed deterministic replay")
                    if i not in done:
                        values.append(value)
                append(answers, values)
                done.update({r["ordinal"]: r for r in values})
                if offset % 200 == 0:
                    print(method, name, condition, len(done), "/", len(records), flush=True)
                if needs_probe:
                    probe = [0, len(batch) - 1]
                    probes = []
                    if direct:
                        with torch.no_grad():
                            replay, _ = model.batch([example for _, example in batch])
                        if [int(row[0].argmax()) for row in replay] != [ids[0] for _, ids in pred]:
                            raise ValueError("Identical direct-model batch changed first tokens")
                    for pos in probe:
                        i, example = batch[pos]
                        answer, tokens = generate(model, [example], limit)[0]
                        probes.append(
                            dict(
                                ordinal=i,
                                singleton=answer,
                                batch=pred[pos][0],
                                same_tokens=tokens == pred[pos][1],
                                **(
                                    {"same_batch_first_tokens_verified": len(batch)}
                                    if direct
                                    else {}
                                ),
                                **model.last_prefill[0],
                            )
                        )
                    atomic(directory / "batch_replay.json", probes)
            assert len(done) == len(records)
            metrics = (
                aggregate([v["detection_score"] for v in done.values()])
                if detection
                else dict(accuracy=sum(a["score"] for a in done.values()) / len(done))
            )
            atomic(
                directory / "summary.json",
                dict(n=len(done), weights=binding, sha256=sha(answers), **metrics),
            )
            if status_callback is not None:
                status_callback()
            elif direct:
                from scripts.prepare_direct_grounding import write_status

                write_status()
            else:
                from scripts.report_grounded_continuation import status

                status()


@torch.no_grad()
def check_batching(method):
    """Replay persisted decisions with identical groups and inspect singleton margins."""
    from scripts.prepare_image_grounding_v1 import rows

    model = SemanticModel(method)
    folder = BASE / method
    checkpoint = RUN / method / "selected.pt"
    assert sha(checkpoint) == read(folder / "selection.json")["sha256"]
    restore(model, checkpoint)
    result = []
    for name in ("RealWorldQA", "MMStar"):
        records = read(OLD / "data" / (name + ".json"))["records"]
        texts = ["".join(m["value"] for m in r["message"] if m["type"] == "text") for r in records]
        indices = sorted(range(len(records)), key=lambda i: (len(model.suffix(texts[i])), i))
        for mode in ("correct", "shuffled"):
            journal_path = folder / "public" / name / mode / "predictions.jsonl"
            answers = {r["ordinal"]: r for r in rows(journal_path)}
            for offset in (0, 20 * (len(indices) // 40)):
                group = indices[offset : offset + 20]
                batch = [(texts[i], answers[i]["input_image"], "") for i in group]
                batched, _ = model.batch(batch)
                mismatch = [
                    i
                    for i, out in zip(group, batched)
                    if int(out[0].argmax()) != answers[i]["generated_token_ids"][0]
                ]
                if mismatch:
                    raise ValueError(
                        f"Same-group first-token replay disagreed for {name} {mode} {mismatch}"
                    )
                for pos in (0, 10, 19):
                    i = group[pos]
                    single, _ = model.batch([batch[pos]])
                    full = batched[pos][0]
                    one = single[0][0]
                    top = full.topk(2).values
                    result.append(
                        dict(
                            dataset=name,
                            condition=mode,
                            ordinal=i,
                            group=group,
                            batch_token=int(full.argmax()),
                            singleton_token=int(one.argmax()),
                            batch_top2_margin=float(top[0] - top[1]),
                            max_choice_logit_difference=float(
                                (full[model.options] - one[model.options]).abs().max()
                            ),
                        )
                    )
    atomic(
        folder / "batch_diagnostic.json",
        dict(
            weights=sha(checkpoint),
            same_group_first_tokens_checked=160,
            same_group_mismatches=0,
            singleton_probes=result,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["R2", "R5", "R6"], required=True)
    parser.add_argument("--check-batching", action="store_true")
    args = parser.parse_args()
    if args.check_batching:
        check_batching(args.method)
    else:
        run(args.method)
