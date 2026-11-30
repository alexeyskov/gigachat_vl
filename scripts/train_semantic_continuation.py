"""Visually supervised continuation with an image-only concept prefix and suffix LoRA."""

import argparse
import collections
import functools
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
from torch.nn import functional as F
from scripts.train_grounded_continuation import (
    GroundedModel,
    BASE,
    RUN,
    feature,
    load_best,
    read,
    sha,
    atomic,
    save,
    measure,
    log,
    paired_examples,
)
from scripts.fit_visual_concepts import ConceptHead, scene_data

INTERVAL = 64
STEPS = 384


class AttentionDelta(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.A = nn.Linear(base.in_features, 16, bias=False, dtype=torch.float32, device="cuda")
        self.B = nn.Linear(16, base.out_features, bias=False, dtype=torch.float32, device="cuda")
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + 2 * self.B(self.A(x)).to(x.dtype)


def install_attention_deltas(model):
    deltas = nn.ModuleDict()
    for i, layer in enumerate(model.base.model.layers[-8:]):
        for name in ("q_proj", "o_proj"):
            att = layer.self_attn
            wrapped = AttentionDelta(getattr(att, name))
            setattr(att, name, wrapped)
            deltas[f"{i}_{name}_A"] = wrapped.A
            deltas[f"{i}_{name}_B"] = wrapped.B
    return deltas


class SemanticModel(GroundedModel):
    def __init__(self, method):
        super().__init__(method)
        # Past K/V are calculated by the frozen parent on its fixed system prefix.
        self.deltas = install_attention_deltas(self.model)
        state = torch.load(RUN / "concepts/best.pt", map_location="cuda", weights_only=True)
        self.vocab = state["vocab"]
        self.prior = state["prevalence"].cuda().clamp_min(0.001)
        self.head = ConceptHead(len(self.vocab)).cuda().eval().requires_grad_(False)
        self.head.load_state_dict(state["head"])
        self.semantic_state = nn.ModuleDict(dict(projector=self.projector, attention=self.deltas))
        self.params = list(self.semantic_state.parameters())

    def visual(self, features):
        # Center the donor features using train images only and remove the MLP's zero-input bias.
        x = ((features.float() - self.head.mean) / self.head.std).clamp(-6, 6)
        y = self.projector(x) - self.projector(torch.zeros_like(x[:1, :1]))
        return (F.normalize(y.float(), dim=-1) * self.rms * math.sqrt(y.shape[-1])).to(
            self.embed.weight.dtype
        )

    @torch.no_grad()
    @functools.lru_cache(8000)
    def scene_tokens(self, rgb):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            score, spatial = self.head(feature(rgb)[None].cuda())
        # Favor distinctive, confident concepts. Suppress duplicate adjective/noun strings.
        rank = (score[0].float() - 0.24 * self.prior.log()).argsort(descending=True)[:40].tolist()
        entries = []
        seen = set()
        for j in rank:
            name = self.vocab[j]
            noun = name.split()[-1]
            if noun in seen:
                continue
            seen.add(noun)
            grid = spatial[0, :, j].float().reshape(4, 4)
            x = int(grid.amax(0).argmax())
            y = int(grid.amax(1).argmax())
            entries.append(
                f"{name} ({['left', 'center-left', 'center-right', 'right'][x]}, {['top', 'upper', 'lower', 'bottom'][y]})"
            )
            if len(entries) == 7:
                break
        return self.ids("\nVisual observations: " + ", ".join(entries) + ".\n")


def training_data():
    qa = read(BASE / "train_qa.json")
    pairs = read(BASE / "train.json")
    groups = collections.defaultdict(set)
    for r in qa:
        groups[r["q"]].add(r["answer"])
    facts = read(BASE / "spatial_pairs.json")
    scene = read(BASE / "scene_choices.json")
    return qa, pairs, groups, facts, scene


def vary(pair, groups, rng):
    values = pair["options"]
    extra = sorted(groups.get(pair["q"], set()) - set(values))
    opts = list(values) + rng.sample(extra, min(len(extra), rng.choice((0, 1, 2))))
    rng.shuffle(opts)
    return dict(pair, options=opts, targets=[opts.index(values[i]) for i in pair["targets"]])


def prepare_facts():
    data = read(BASE / "concept_data.json")
    true, _ = scene_data(data)
    rng = random.Random(109)
    questions = collections.defaultdict(dict)
    scene = {}
    for h in data["train"]:
        boxes, places = true[h]
        by_name = collections.defaultdict(list)
        for tags, box in boxes:
            by_name[tags[0]].append((box, tags))
        covered = set(by_name)
        scene[h] = sorted(covered)
        for name, objects in by_name.items():
            if len(objects) == 1:
                (x1, y1, x2, y2), tags = objects[0]
                for axis, v, answers in [
                    ("horizontal", (x1 + x2) / 2, ["left", "middle", "right"]),
                    ("vertical", (y1 + y2) / 2, ["top", "middle", "bottom"]),
                ]:
                    if min(abs(v - 0.33), abs(v - 0.67)) < 0.04:
                        continue
                    q = f"Where is the {name} in the image along the {axis} axis?"
                    questions[q][h] = answers[0 if v < 0.33 else 2 if v > 0.67 else 1]
                colors = {
                    "red",
                    "orange",
                    "yellow",
                    "green",
                    "blue",
                    "purple",
                    "black",
                    "gray",
                    "white",
                    "brown",
                    "pink",
                }
                c = [t[: -(len(name) + 1)] for t in tags[1:] if t[: -(len(name) + 1)] in colors]
                if len(c) == 1:
                    questions[f"What color is the {name}?"][h] = c[0]
            if len(objects) <= 6:
                questions[f"How many {name} objects are annotated in the scene?"][h] = str(
                    len(objects)
                )
    facts = []
    for q, annotations in sorted(questions.items()):
        values = sorted(set(annotations.values()))
        if len(values) < 2:
            continue
        items = list(annotations.items())
        rng.shuffle(items)
        while len(items) > 1:
            h, a = items.pop()
            other = next((i for i, (_, v) in enumerate(items) if v != a), None)
            if other is None:
                continue
            k, b = items.pop(other)
            opts = [a, b] + rng.sample(
                [v for v in values if v not in (a, b)], min(2, len(values) - 2)
            )
            rng.shuffle(opts)
            facts.append(
                dict(q=q, images=[h, k], options=opts, targets=[opts.index(a), opts.index(b)])
            )
    # Both matched images have their own labeled class; distractors are absent from both graphs.
    all_names = sorted({n for names in scene.values() for n in names})
    choices = []
    for _ in range(16000):
        h, k = rng.sample(data["train"], 2)
        left = set(scene[h])
        right = set(scene[k])
        if not left - right or not right - left:
            continue
        a = rng.choice(sorted(left - right))
        b = rng.choice(sorted(right - left))
        opts = [a, b] + rng.sample(sorted(set(all_names) - left - right), rng.choice((1, 2)))
        rng.shuffle(opts)
        choices.append(
            dict(
                q="Which of these objects can you see in the image?",
                images=[h, k],
                options=opts,
                targets=[opts.index(a), opts.index(b)],
            )
        )
    atomic(BASE / "spatial_pairs.json", facts)
    atomic(BASE / "scene_choices.json", choices)
    print("new training pairs", len(facts), len(choices), flush=True)


def restore(model, path):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if ck["parent"] != model.binding or ck["head_sha256"] != sha(RUN / "concepts/best.pt"):
        raise ValueError("Checkpoint parent/visual head differs")
    model.semantic_state.load_state_dict(ck["adapter"])
    return ck


def main(method):
    model = SemanticModel(method)
    warm = RUN / method / "best.pt"
    load_best(model, warm)
    out = BASE / method / "semantic"
    out.mkdir(parents=True, exist_ok=True)
    qa, pairs, groups, facts, scene = training_data()
    rng = random.Random(77)
    dev = [vary(p, groups, rng) for p in read(BASE / "dev.json")]
    optimizer = torch.optim.AdamW(
        [
            dict(params=model.projector.parameters(), lr=4e-4),
            dict(params=model.deltas.parameters(), lr=1.5e-4),
        ],
        weight_decay=0.01,
    )
    assert sum(p.numel() for p in model.params) == sum(
        p.numel() for p in model.model.parameters() if p.requires_grad
    )
    metadata = dict(
        parent=model.binding,
        head_sha256=sha(RUN / "concepts/best.pt"),
        warm_sha256=sha(warm),
        steps=STEPS,
        seed=42,
        attention_rank=16,
        alpha=32,
        dropout=0,
        attention_layers=8,
        trainable=sum(p.numel() for p in model.params),
        selection="max dev(correct-shuffled); first in a tie",
        dev_fingerprint=__import__("hashlib").sha256(str(dev).encode()).hexdigest(),
    )
    configuration = out / "config.json"
    if configuration.exists() and read(configuration) != metadata:
        raise ValueError("Parent, visual head, warm-up weights or validation configuration changed")
    atomic(configuration, metadata)
    best_path = RUN / method / "selected.pt"
    last = RUN / method / "semantic_last.pt"
    start = 0
    best = -2
    if last.exists():
        state = restore(model, last)
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        best = state["best_metric"]
    else:
        val = measure(model, dev)
        atomic(out / "dev_0.json", val)
        log(out, "before", correct=val["correct"], shuffled=val["shuffled"])
    for step in range(start + 1, STEPS + 1):
        rng = random.Random(1979 + step)
        batch = [vary(p, groups, rng) for p in rng.sample(pairs, 4)]
        batch += rng.sample(facts, 3) + rng.sample(scene, 2)
        examples = [r for p in batch for r in paired_examples(p)]
        examples.extend((r["q"], r["image"], r["answer"]) for r in rng.sample(qa, 2))
        logits, targets = model.batch(examples, supervised=True)
        ces = []
        margins = []
        for i, (v, ids) in enumerate(zip(logits, targets)):
            per = F.cross_entropy(v, torch.tensor(ids, device="cuda"), reduction="none")
            ces.append(per[:-1].mean() + 0.1 * per[-1])
            if i < 2 * len(batch):
                a, b = batch[i // 2]["targets"][:: 1 if i % 2 == 0 else -1]
                margins.append(v[0, model.options[a]] - v[0, model.options[b]])
        ce = torch.stack(ces).mean()
        rank = F.softplus(1 - torch.stack(margins).reshape(-1, 2).mean(-1)).mean()
        loss = ce + 0.8 * rank
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.params, 1.0, error_if_nonfinite=True)
        factor = 0.2 + 0.8 * (1 + math.cos(math.pi * step / STEPS)) / 2
        for group, lr in zip(optimizer.param_groups, [4e-4, 1.5e-4]):
            group["lr"] = lr * factor
        optimizer.step()
        if step == 1 or step % 16 == 0:
            log(
                out,
                "update",
                step=step,
                total=STEPS,
                loss=float(loss.detach()),
                grad_norm=float(norm),
            )
        if step % INTERVAL == 0:
            val = measure(model, dev)
            atomic(out / f"dev_{step}.json", val)
            delta = val["correct"] - val["shuffled"]
            state = dict(
                parent=model.binding,
                step=step,
                head_sha256=metadata["head_sha256"],
                adapter=model.semantic_state.state_dict(),
            )
            if delta > best:
                save(best_path, state)
                best = delta
            save(last, dict(**state, optimizer=optimizer.state_dict(), best_metric=best))
            log(out, "validation", step=step, correct=val["correct"], shuffled=val["shuffled"])
    selected = restore(model, best_path)
    # The paired held-out rows use the original two options, for a direct warm-up comparison.
    val = measure(model, read(BASE / "test.json"))
    atomic(out / "test.json", val)
    atomic(
        BASE / method / "selection.json",
        dict(
            step=selected["step"],
            sha256=sha(best_path),
            parent=model.binding,
            semantic_head=metadata["head_sha256"],
            dev_gain_pp=100 * best,
        ),
    )
    log(
        out,
        "completed",
        step=selected["step"],
        test_correct=val["correct"],
        test_shuffled=val["shuffled"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["R2", "R5", "R6"])
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    if args.prepare:
        prepare_facts()
    else:
        main(args.method)
