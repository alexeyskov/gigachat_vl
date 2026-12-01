"""Continue each selected direct Giga model using spatial detail and grounded supervision."""

import argparse
import collections
import functools
import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
from torch.nn import functional as F

from scripts.cache_spatial_grounding import DET, OUT, RUN, PRIOR, feature
from scripts.train_direct_grounding import DirectModel, RUN as DIRECT_RUN
from scripts.train_grounded_continuation import (
    BASE,
    log,
    save,
    measure,
    paired_examples,
)
from scripts.train_semantic_continuation import training_data, vary
from scripts.prepare_image_grounding_v1 import read, rows, sha, freeze, atomic
from scripts.eval_grounded_continuation import generate, run_public
from scripts.report_spatial_grounding import status
from src.dataset.vision_cache import ensure_disk_space
from src.eval.research_detection_v1 import score_record, aggregate


def group_subcells(values):
    batch, cells, width = values.shape
    if cells != 64:
        raise ValueError("Expected an 8 by 8 donor grid")
    return (
        values.reshape(batch, 4, 2, 4, 2, width)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(batch, 16, 4, width)
    )


def spatial_prefix(features, projector, bridge, gates, rms, dtype):
    coarse = bridge(features[:, :16], projector, rms).to(dtype)
    fine = (
        (features[:, 16:].float() - bridge.recognizer.mean)
        / bridge.recognizer.std
    ).clamp(-6, 6)
    values = group_subcells(projector(fine).float())
    detail = (
        F.normalize(values - values.mean(2, keepdim=True), dim=-1)
        * rms
        * math.sqrt(values.shape[-1])
    )
    residual = detail * gates.tanh()[None, None, :, None]
    spatial = coarse[:, 2:].float() + residual.flatten(1, 2)
    return torch.cat([coarse[:, :2], spatial.to(coarse.dtype)], dim=1)


class SpatialModel(DirectModel):
    feature = staticmethod(feature)

    def __init__(self, method):
        receipt = read(PRIOR / method / "selection.json")
        prior = DIRECT_RUN / method / "best.pt"
        if sha(prior) != receipt["sha256"]:
            raise ValueError("Direct checkpoint changed")
        ck = torch.load(prior, map_location="cpu", weights_only=True)
        super().__init__(method, ck["classes"])
        if self.binding != ck["parent"]:
            raise ValueError("Direct checkpoint belongs to another base")
        self.state.load_state_dict(ck["adapter"])
        self.fine = nn.ParameterDict(
            {"gates": nn.Parameter(torch.zeros(4, device="cuda"))}
        )
        self.state["fine"] = self.fine
        self.direct_sha = receipt["sha256"]
        original_prefix = self.prefix
        self.refresh_prefix()
        self.prefix_audit = dict(
            tokens=len(self.prefix_ids),
            changed_layers=sum(
                not (torch.equal(k0, k1) and torch.equal(v0, v1))
                for (k0, v0), (k1, v1) in zip(original_prefix, self.prefix, strict=True)
            ),
            layers=len(self.prefix),
        )

    def visual(self, features):
        return spatial_prefix(features, self.projector, self.bridge, self.fine["gates"], self.rms, self.embed.weight.dtype)


@functools.lru_cache(8192)
def detection_weights(tokenizer, answer):
    encoding = tokenizer.backend_tokenizer.encode(answer, add_special_tokens=False)
    # Give the presence decision its own term. Within each coordinate emphasize its leading digit.
    weights = [1.0] * (len(encoding.ids) + 1)
    numeric = [
        (m.start(1), m.end(1))
        for m in re.finditer(r"(?<=[\[,])([0-9]+)(?=[,\]])", answer)
    ]
    for i, (start, end) in enumerate(encoding.offsets):
        for a, b in numeric:
            if start < b and a < end:
                weights[i] = 4.0 if start <= a else 2.0
                break
    return encoding.ids, weights


def answer_loss(logits, ids, model, answer=None):
    target = torch.tensor(ids, device=logits.device)
    ce = F.cross_entropy(logits, target, reduction="none")
    if answer is None:
        return ce[:-1].mean() + 0.10 * ce[-1]
    tokens, w = detection_weights(model.tok, answer)
    if ids[:-1] != tokens:
        raise ValueError("Coordinate weights do not align to supervised tokens")
    weights = ce.new_tensor(w)
    return 0.80 * (ce * weights).sum() / weights.sum() + 0.20 * ce[0]


def native_example(r):
    return r["question"], r["image_hashes"][0], r["answer"]


def get_data(protocol):
    qa, pairs, groups, facts, scene = training_data()
    relations = read(PRIOR / "relations.json")
    vqa = read(PRIOR / "replay.json")["vqa"]
    geom = read(OUT / "scene_boxes.json")
    det = collections.defaultdict(list)
    train_ids = set(protocol["train_detection_ids"])
    for r in rows(DET / "detection_train.jsonl"):
        if r["record_id"] in train_ids:
            det[r["detection"]["query_kind"]].append(native_example(r))
    rng = random.Random(77)
    dev = [vary(p, groups, rng) for p in read(BASE / "dev.json")]
    dev_ids = set(protocol["detection_dev_ids"])
    det_dev = [
        r for r in rows(DET / "detection_validation.jsonl") if r["record_id"] in dev_ids
    ]

    def batch(step):
        rng = random.Random(420000 + step)
        group = [vary(p, groups, rng) for p in rng.sample(pairs, 3)]
        group += [rng.choice(s) for s in (relations, facts, scene)]
        open_qa = [
            (r["q"], r["image"], r["answer"])
            for r in (rng.choice(qa), rng.choice(vqa), rng.choice(vqa))
        ]
        g = rng.choice(geom)
        detection = [
            rng.choice(det["class_all"]),
            rng.choice(det[("spatial", "all80", "negative")[step % 3]]),
            (g["q"], g["image"], g["answer"]),
        ]
        return group, open_qa, detection

    return batch, dev, det_dev


@torch.no_grad()
def validate(model, dev, det_dev):
    model.refresh_prefix()
    v = measure(model, dev)
    scores = []
    for i in range(0, len(det_dev), 6):
        group = det_dev[i : i + 6]
        answers = generate(
            model, [(q, h, "") for q, h, _ in map(native_example, group)], 256
        )
        scores.extend(
            score_record(r, a) for r, (a, _) in zip(group, answers, strict=True)
        )
    detection = aggregate(scores)
    return dict(
        correct=v["correct"],
        shuffled=v["shuffled"],
        detection=detection,
        rows=v["rows"],
        boxes=scores,
        metric=0.8 * v["correct"] + 0.2 * detection["primary_score"] / 100,
    )


def optimize(model, optimizer, batch):
    pairs, qa, boxes = batch
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for i in range(0, len(pairs), 2):
        group = pairs[i : i + 2]
        pred, ids = model.batch(
            [r for p in group for r in paired_examples(p)], supervised=True
        )
        terms = []
        for j, (logits, labels) in enumerate(zip(pred, ids, strict=True)):
            p = group[j // 2]
            a, b = p["targets"][:: 1 if j % 2 == 0 else -1]
            choices = logits[0, model.options[: len(p["options"])]]
            # Enforce both labelled sides separately. A huge margin on one image cannot cancel a wrong sign on the other.
            terms.append(
                answer_loss(logits, labels, model)
                + 0.35 * F.softplus(1 - (choices[a] - choices[b]))
            )
        loss = 0.50 / 3 * torch.stack(terms).mean()
        loss.backward()
        total += float(loss.detach())
    for examples, weight, detection in [(qa, 0.20, False), (boxes, 0.30, True)]:
        pred, ids = model.batch(examples, supervised=True)
        loss = (
            weight
            * torch.stack(
                [
                    answer_loss(v, y, model, r[2] if detection else None)
                    for v, y, r in zip(pred, ids, examples, strict=True)
                ]
            ).mean()
        )
        loss.backward()
        total += float(loss.detach())
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.state.parameters() if p.requires_grad],
        1.0,
        error_if_nonfinite=True,
    )
    gate_grad = model.fine["gates"].grad.detach().abs().max().item()
    optimizer.step()
    return dict(
        loss=total,
        grad_norm=float(norm),
        gate_grad_max=gate_grad,
        gates=model.fine["gates"].detach().tolist(),
    )


def train(method, until):
    protocol = read(OUT / "protocol.json")
    steps = protocol["steps"]
    if until is None:
        until = steps
    if not 1 <= until <= steps:
        raise ValueError("Invalid training boundary")
    out, weights = OUT / method, RUN / method
    out.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    last = weights / "last.pt"
    if until < steps and last.is_file():
        saved = torch.load(last, weights_only=True, mmap=True, map_location="cpu")
        prior = read(PRIOR / method / "selection.json")
        expected = dict(direct_sha256=prior["sha256"], parent=prior["parent"], protocol_sha256=sha(OUT / "protocol.json"))
        if saved["identity"] != expected:
            raise ValueError("Warm-up checkpoint identity changed")
        if saved["step"] >= until:
            return
        del saved
    ensure_disk_space(weights, 600 * 1024**2, 32 * 1024**3)
    torch.manual_seed(42)
    torch.set_num_threads(3)
    m = SpatialModel(method)
    atomic(out / "prefix_audit.json", dict(direct_sha256=m.direct_sha, **m.prefix_audit))
    m.bridge.recognizer.eval()
    rates = [1.5e-4, 8e-5, 1e-4, 0.004]
    opt = torch.optim.AdamW(
        [
            dict(params=params, lr=lr)
            for params, lr in zip(
                [
                    m.projector.parameters(),
                    m.deltas.parameters(),
                    [m.bridge.locations, m.bridge.semantic.weight],
                    m.fine.parameters(),
                ],
                rates,
            )
        ],
        weight_decay=0.01,
    )
    ident = dict(
        direct_sha256=m.direct_sha,
        parent=m.binding,
        protocol_sha256=sha(OUT / "protocol.json"),
    )
    freeze(
        out / "training.json",
        dict(
            **ident,
            steps=steps,
            optimizer="AdamW",
            learning_rates=rates,
            image_tokens=66,
            grid=[8, 8],
            selection=protocol["selection"],
            seed=42,
        ),
    )
    batch, dev, det_dev = get_data(protocol)
    step, best, best_step = 0, -1.0, 0
    if last.exists():
        ck = torch.load(last, weights_only=True, map_location="cpu")
        if ck["identity"] != ident:
            raise ValueError("Resume mismatch")
        m.state.load_state_dict(ck["adapter"])
        opt.load_state_dict(ck["optimizer"])
        step, best, best_step = ck["step"], ck["best_metric"], ck["best_step"]
        del ck

    if method == "R5" and not (out / f"routing_start_{step}.json").exists():
        from scripts.audit_grounding_routes import probe

        probe(m, out / f"routing_start_{step}.json", dev[:32], step)

    def checkpoint(i):
        nonlocal best, best_step
        state = dict(identity=ident, step=i, adapter=m.state.state_dict())
        if i % 64 == 0:
            v = validate(m, dev, det_dev)
            if method == "R5":
                from scripts.audit_grounding_routes import probe

                probe(m, out / f"routing_dev_{i}.json", dev[:32], i)
            atomic(out / f"dev_{i}.json", v)
            if v["metric"] > best:
                save(weights / "best.pt", state)
                best, best_step = v["metric"], i
            log(
                out,
                "validation",
                step=i,
                correct=v["correct"],
                shuffled=v["shuffled"],
                f1=v["detection"]["primary_score"],
                best_step=best_step,
            )
            status()
        save(
            last,
            dict(
                **state,
                optimizer=opt.state_dict(),
                best_metric=best,
                best_step=best_step,
            ),
        )

    if not last.exists():
        sample = paired_examples(dev[0])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            feats = torch.stack([m.feature(h) for _, h, _ in sample]).cuda()
            assert torch.equal(m.visual(feats), DirectModel.visual(m, feats[:, :16]))
            assert not torch.equal(m.visual(feats)[0], m.visual(feats)[1])
            assert len(m.ids("[]")) == 1 and m.ids("[]")[0] != m.ids('[{"bbox_2d"')[0]
        checkpoint(0)
    for i in range(step + 1, until + 1):
        m.refresh_prefix()
        for g, rate in zip(opt.param_groups, rates):
            g["lr"] = rate * (0.2 + 0.8 * (1 + math.cos(math.pi * (i - 1) / steps)) / 2)
        stats = optimize(m, opt, batch(i))
        if i == 1 or i % 8 == 0:
            log(out, "update", step=i, total=steps, **stats)
            status()
        if i == 1 and not stats["gate_grad_max"] > 0:
            raise ValueError("Spatial residual received no gradient")
        if i % 32 == 0 or i == until:
            checkpoint(i)
    if until == steps:
        freeze(
            out / "selection.json",
            dict(
                **ident, step=best_step, sha256=sha(weights / "best.pt"), dev_score=best
            ),
        )


def restore_spatial(method):
    out = OUT / method
    receipt = read(out / "selection.json")
    path = RUN / method / "best.pt"
    if sha(path) != receipt["sha256"]:
        raise ValueError("Selected weight changed")
    m = SpatialModel(method)
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if (
        ck["identity"]
        != {k: receipt[k] for k in ("direct_sha256", "parent", "protocol_sha256")}
        or ck["identity"]["direct_sha256"] != m.direct_sha
    ):
        raise ValueError("Parent chain mismatch")
    m.state.load_state_dict(ck["adapter"])
    m.refresh_prefix()
    return m, receipt["sha256"]


def evaluate(method):
    torch.set_num_threads(3)
    out = OUT / method
    m, binding = restore_spatial(method)
    if method == "R5":
        from scripts.audit_grounding_routes import probe

        _, dev, _ = get_data(read(OUT / "protocol.json"))
        probe(m, out / "routing_selected.json", dev[:32], read(out / "selection.json")["step"])
    atomic(out / "fresh_pairs.json", measure(m, read(PRIOR / "fresh_test.json")))
    run_public(
        m,
        out,
        method,
        binding,
        direct=True,
        preprocessing="66 continuous tokens; refreshed prefix and 8x8 detail residual",
        status_callback=status,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--method", choices=["R2", "R5", "R6"], required=True)
    parser.add_argument("--until", type=int)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.method)
    else:
        train(args.method, args.until)
