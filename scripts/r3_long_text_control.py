"""Shared text-only control for the remaining budget after paired vision evaluations."""

from collections import defaultdict
import hashlib

import torch
from scripts.eval_route_refinement import completed_predictions
from scripts.prepare_image_grounding_v1 import atomic, freeze, sha
from scripts.r3_bridge_trial import restore
from scripts.r3_long_trial import OUT, PUBLIC, PARENT, gqa_inputs, public_inputs
from scripts.run_image_grounding_v1 import append
from src.eval.research_benchmark_model_v1 import prepare_interleaved
from src.eval.vlm_benchmark_runtime_v1 import check_harness


@torch.no_grad()
def run():
    check_harness()
    from vlmeval.dataset.utils.multiple_choice import extract_answer_from_item

    model, _ = restore("transfer")

    def forbid_projector(*args):
        raise RuntimeError("Text-only generation entered the visual projector")

    hook = model.model.projector.register_forward_pre_hook(forbid_projector)
    try:
        for name in ("GQA_new", *PUBLIC):
            raw = gqa_inputs("test") if name == "GQA_new" else public_inputs(name)
            work = [
                dict(
                    id=r["id"],
                    q=r["q"],
                    target=r["target"],
                    options=r["options"],
                    source=r["source"],
                    condition="text_only",
                    text_sha256=hashlib.sha256(r["q"].encode()).hexdigest(),
                )
                for r in raw
                if r["condition"] == "correct"
            ]
            directory = OUT / "text_only" / name
            directory.mkdir(parents=True, exist_ok=True)
            freeze(
                directory / "protocol.json",
                dict(
                    trial=sha(OUT / "protocol.json"),
                    parent=PARENT,
                    scorer="pinned VLMEvalKit",
                    modality="literal question only; no image marker or visual input tokens; projector hook forbids execution",
                    inputs=hashlib.sha256(repr(work).encode()).hexdigest(),
                ),
            )
            protocol = sha(directory / "protocol.json")
            file = directory / "predictions.jsonl"
            done = completed_predictions(file, work, protocol)
            batches = defaultdict(list)
            for r in work:
                if (r["id"], "text_only") in done:
                    continue
                msg = [dict(type="text", value=r["q"])]
                p = prepare_interleaved(model.model, msg, 64)
                assert not p["modality_mask"].any() and p["visual_token_counts"] == []
                batches[p["prefill_tokens"]].append(r)
            for batch in batches.values():
                for i in range(0, len(batch), 8):
                    group = batch[i : i + 8]
                    outputs = model.parent.generate_many(
                        [[dict(type="text", value=r["q"])] for r in group]
                    )
                    values = []
                    for r, p in zip(group, outputs, strict=True):
                        assert p["visual_token_counts"] == []
                        choice = extract_answer_from_item(
                            None,
                            dict(
                                question=r["q"],
                                prediction=p["prediction"],
                                **r["options"],
                            ),
                            dataset_name=name,
                        )["opt"]
                        values.append(
                            dict(
                                **r,
                                protocol=protocol,
                                answer=p["prediction"],
                                choice=choice,
                                score=int(choice == r["target"]),
                                prompt_sha256=p["prompt_sha256"],
                                visual_tokens=[],
                                ids=p["generated_token_ids"],
                            )
                        )
                    append(file, values)
            all_records = completed_predictions(file, work, protocol)
            if len(all_records) != len(work):
                raise RuntimeError("Incomplete text-only data")
            atomic(
                directory / "summary.json",
                dict(
                    n=len(work),
                    correct=sum(r["score"] for r in all_records.values()),
                    predictions_sha256=sha(file),
                    parent=PARENT,
                    verified_zero_visual_tokens=True,
                ),
            )
    finally:
        hook.remove()
