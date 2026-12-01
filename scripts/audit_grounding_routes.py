"""Count visual/text assignments to the added Giga R5 experts on identifiable forwards."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_image_grounding_v1 import read, atomic

OUT = ROOT / "research_results/spatial_grounding_v2"


def counts(layers):
    result = {}
    for modality, index in (("text", 0), ("image", 1)):
        new, total, used = 0, 0, 0
        for layer in layers:
            slots = layer["dispatch_counts_text_visual"][index]
            n = sum(slots[layer["old_experts"] :])
            new += n
            total += sum(slots)
            used += int(n > 0)
        result[modality] = dict(
            new=new, total=total, layers_using_new=used, layers=len(layers)
        )
    return result


def training_snapshots():
    root = ROOT / "runs/research/common_pool_v1/giga31__qwen25__R5__common8_v1"
    result = {}
    for path in sorted(root.glob("*/routing_diagnostics.json")):
        d = read(path)
        result[d["phase"]] = dict(
            scope=d["scope"],
            step=d["step"],
            source=str(path.relative_to(ROOT)),
            **counts(d["layers"]),
        )
    atomic(OUT / "R5_training_routes.json", result)
    return result


def probe(model, path, pairs, step):
    from contextlib import ExitStack
    from unittest.mock import patch
    import torch
    from scripts.train_grounded_continuation import paired_examples
    from src.model.research_moe import iter_research_moe

    layers = list(iter_research_moe(model.model.base))
    if len(layers) != 25:
        raise ValueError("Expected all R5 expanded layers")
    def run():
        batches = []
        correct = shuffled = 0
        for start in range(0, len(pairs), 4):
            batch = pairs[start : start + 4]
            pred, _ = model.batch([r for p in batch for r in paired_examples(p)])
            choices = [model.tok.decode([int(v[0].argmax())]).strip() for v in pred]
            for i, p in enumerate(batch):
                for side, target in enumerate(p["targets"]):
                    expected = chr(65 + target)
                    correct += choices[2*i + side] == expected
                    shuffled += choices[2*i + 1-side] == expected
            batches.append(counts([layer.diagnostics() for layer in layers]))
        return dict(batches=batches, correct=correct, shuffled=shuffled, n=2*len(pairs))

    def force_one(layer):
        native = layer._selection_scores
        def select(*args):
            scores = native(*args)
            visual = layer._modality_mask.reshape(-1)
            new = scores[:, layer.old_count:].argmax(1, keepdim=True) + layer.old_count
            forced = scores.scatter(1, new, scores.amax(1, keepdim=True) + 1)
            return torch.where(visual[:,None], forced, scores)
        return select

    model.refresh_prefix()
    with torch.no_grad():
        natural = run()
        with ExitStack() as stack:
            for layer in layers:
                stack.enter_context(patch.object(layer, "_selection_scores", force_one(layer)))
            forced = run()
        if not all(b["image"]["new"] > 0 for b in forced["batches"]):
            raise ValueError("Forced route did not reach a new expert")
    atomic(
        path,
        dict(
            step=step,
            scope="GQA dev answer prefill, excluding cached system prefix and padding",
            parent=model.direct_sha,
            question_ids=[i for p in pairs for i in p["ids"]],
            natural=natural, forced_one_visual_slot=forced,
        ),
    )


if __name__ == "__main__":
    print(json.dumps(training_snapshots(), indent=2))
