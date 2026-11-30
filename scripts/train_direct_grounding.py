"""Distil the lexical teacher into a fixed-length, continuous image-to-Giga prefix."""

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
from torch.nn import functional as F
from scripts.fit_visual_concepts import ConceptHead
from scripts.prepare_direct_grounding import OUT, RUN, write_status
from scripts.prepare_image_grounding_v1 import read, sha, freeze, atomic
from scripts.train_grounded_continuation import (
    GroundedModel,
    BASE,
    RUN as TEACHER_RUN,
    paired_examples,
    log,
    measure,
    save,
)
from scripts.train_semantic_continuation import (
    SemanticModel,
    restore,
    install_attention_deltas,
    training_data,
    vary,
)

STEPS = 256


class DirectBridge(nn.Module):
    """Dense spatial probabilities project to continuous vectors. No tokenizer or decoded labels."""

    def __init__(self, classes, hidden):
        super().__init__()
        self.recognizer = ConceptHead(classes)
        self.register_buffer("log_prior", torch.zeros(classes))
        self.semantic = nn.Linear(classes, 2 * hidden, bias=False)
        self.locations = nn.Parameter(torch.zeros(16, hidden))
        self.hidden = hidden

    def forward(self, features, projector, rms):
        global_scores, local_scores = self.recognizer(features)
        local = 0.72 * local_scores.float() + 0.28 * global_scores[:, None, :].float()
        scores = (
            torch.cat([global_scores[:, None, :].float(), local], dim=1) - 0.24 * self.log_prior
        )
        weights = F.softmax(scores / 0.42, dim=-1)
        semantic = self.semantic(weights).reshape(features.shape[0], 17, 2, self.hidden)
        x = ((features.float() - self.recognizer.mean) / self.recognizer.std).clamp(-6, 6)
        projected = projector(x) - projector(torch.zeros_like(x[:1, :1]))

        def normalize(v):
            return F.normalize(v.float(), dim=-1) * rms * math.sqrt(self.hidden)

        spatial = torch.cat(
            [
                normalize(projected)[:, :, None],
                normalize(semantic[:, 1:]),
                normalize(self.locations)[None, :, None].expand(len(features), -1, -1, -1),
            ],
            dim=2,
        )
        return torch.cat([normalize(semantic[:, 0]), spatial.flatten(1, 2)], dim=1)


class DirectModel(GroundedModel):
    def __init__(self, method, classes):
        super().__init__(method)
        self.deltas = install_attention_deltas(self.model)
        self.bridge = DirectBridge(classes, self.embed.weight.shape[1]).cuda()
        self.state = nn.ModuleDict(
            dict(projector=self.projector, attention=self.deltas, bridge=self.bridge)
        )
        self.bridge.recognizer.requires_grad_(False).eval()

    def visual(self, features):
        return self.bridge(features, self.projector, self.rms).to(self.embed.weight.dtype)

    @torch.no_grad()
    def initialize(self, method):
        teacher = torch.load(
            TEACHER_RUN / method / "selected.pt", map_location="cpu", weights_only=True
        )
        head = torch.load(TEACHER_RUN / "concepts/best.pt", map_location="cpu", weights_only=True)
        if self.binding != teacher["parent"] or teacher["head_sha256"] != sha(
            TEACHER_RUN / "concepts/best.pt"
        ):
            raise ValueError("Teacher binding differs")
        nn.ModuleDict(dict(projector=self.projector, attention=self.deltas)).load_state_dict(
            teacher["adapter"]
        )
        self.bridge.recognizer.load_state_dict(head["head"])
        self.bridge.log_prior.copy_(head["prevalence"].clamp_min(0.001).log())
        # Language prototypes initialise a permanent numeric matrix, then train under QA loss.
        # The model used for inference has neither a concept vocabulary nor a text emission path.
        bank = []

        def mean(s):
            ids = torch.tensor(self.ids(" " + s), device="cuda")
            return self.embed(ids).float().mean(0)

        for name in head["vocab"]:
            tokens = name.split()
            bank.append(torch.cat([mean(" ".join(tokens[:-1]) or name), mean(tokens[-1])]))
        self.bridge.semantic.weight.copy_(torch.stack(bank).T)
        locations = [
            mean(y + " " + x)
            for y in ("top", "upper", "lower", "bottom")
            for x in ("left", "center-left", "center-right", "right")
        ]
        self.bridge.locations.copy_(torch.stack(locations))


def batches():
    qa, pairs, groups, facts, scene = training_data()
    relations = read(OUT / "relations.json")
    replay = read(OUT / "replay.json")
    for step in range(1, STEPS + 1):
        rng = random.Random(90307 + step)
        choices = [vary(p, groups, rng) for p in rng.sample(pairs, 4)]
        choices += rng.sample(relations, 2) + rng.sample(facts, 1) + rng.sample(scene, 1)
        extras = [rng.choice(qa), rng.choice(replay["vqa"]), rng.choice(replay["detection"])]
        yield step, choices, extras


def fingerprint(pairs):
    return hashlib.sha256(
        json.dumps(pairs, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


@torch.no_grad()
def collect_teacher(method):
    folder = OUT / method
    folder.mkdir(parents=True, exist_ok=True)
    t = SemanticModel(method)
    teacher = TEACHER_RUN / method / "selected.pt"
    restore(t, teacher)
    result = []
    digests = []
    for step, pairs, _ in batches():
        examples = [r for p in pairs for r in paired_examples(p)]
        logits = []
        for offset in (0, 8):
            outputs, _ = t.batch(examples[offset : offset + 8])
            logits.extend(v[0, t.options].cpu() for v in outputs)
        result.append(torch.stack(logits))
        digests.append(fingerprint(pairs))
        if step % 64 == 0:
            print(method, "teacher batches", step, "/", STEPS, flush=True)
    (RUN / method).mkdir(parents=True, exist_ok=True)
    f = RUN / method / "training_teacher.pt"
    save(f, dict(teacher=sha(teacher), hashes=digests, logits=torch.stack(result)))
    atomic(
        folder / "teacher.json",
        dict(
            sha256=sha(f), weights=sha(teacher), rows=STEPS * 16, input_scope="training pairs only"
        ),
    )


def restore_direct(method, role="best"):
    path = RUN / method / (role + ".pt")
    receipt = read(OUT / method / "selection.json")
    if role == "best" and sha(path) != receipt["sha256"]:
        raise ValueError("Direct checkpoint changed")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = DirectModel(method, ck["classes"])
    if model.binding != ck["parent"]:
        raise ValueError("Direct model parent mismatch")
    model.state.load_state_dict(ck["adapter"])
    return model


def train(method):
    out = OUT / method
    weights = RUN / method
    cache = weights / "training_teacher.pt"
    if sha(cache) != read(out / "teacher.json")["sha256"]:
        raise ValueError("Damaged teacher targets")
    targets = torch.load(cache, map_location="cpu", weights_only=True)
    if targets["teacher"] != sha(TEACHER_RUN / method / "selected.pt"):
        raise ValueError("Distillation targets belong to a different teacher")
    num_classes = read(BASE / "semantic_training.json")["classes"]
    m = DirectModel(method, num_classes)
    m.initialize(method)
    opt = torch.optim.AdamW(
        [
            dict(params=m.projector.parameters(), lr=0.0003),
            dict(params=m.deltas.parameters(), lr=0.00012),
            dict(params=[m.bridge.semantic.weight, m.bridge.locations], lr=0.0002),
        ],
        weight_decay=0.01,
    )
    params = [p for p in m.state.parameters() if p.requires_grad]
    assert not hasattr(m, "scene_tokens") and not any(
        p.requires_grad for p in m.bridge.recognizer.parameters()
    )
    freeze(
        out / "training.json",
        dict(
            parent=m.binding,
            teacher=targets["teacher"],
            steps=STEPS,
            seed=42,
            parameters=sum(p.numel() for p in params),
            num_visual_tokens=66,
            image_derived_text_tokens=0,
            projection="centered donor, 16 spatial cells with 4 vectors each, 2 global continuous vectors",
            distillation="teacher answer-letter distribution, temperature 1.5, correct teacher rows only",
            selection=read(OUT / "protocol.json")["selection"],
        ),
    )
    best = -2
    start = 0
    if (weights / "last.pt").exists():
        ck = torch.load(weights / "last.pt", weights_only=True, map_location="cpu")
        if (ck["parent"], ck["teacher"]) != (m.binding, targets["teacher"]):
            raise ValueError("Resume mismatch")
        m.state.load_state_dict(ck["adapter"])
        opt.load_state_dict(ck["optimizer"])
        start = ck["step"]
        best = ck["best_metric"]
    _, _, groups, _, _ = training_data()
    rng = random.Random(77)
    dev = [vary(p, groups, rng) for p in read(BASE / "dev.json")]
    if not start:
        v = measure(m, dev)
        atomic(out / "dev_0.json", v)
        log(out, "before", correct=v["correct"], shuffled=v["shuffled"])
    for step, pairs, extras in batches():
        if step <= start:
            continue
        if targets["hashes"][step - 1] != fingerprint(pairs):
            raise ValueError("Teacher example order changed")
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for first in (0, 2, 4, 6):
            group = pairs[first : first + 2]
            ex = [r for p in group for r in paired_examples(p)]
            pred, ids = m.batch(ex, supervised=True)
            ce = []
            margins = []
            kd = []
            for i, (v, answer) in enumerate(zip(pred, ids)):
                actual = torch.tensor(answer, device="cuda")
                loss = F.cross_entropy(v, actual, reduction="none")
                ce.append(loss[:-1].mean() + 0.1 * loss[-1])
                p = group[i // 2]
                a, b = p["targets"][:: 1 if i % 2 == 0 else -1]
                logits = v[0, m.options[: len(p["options"])]]
                margins.append(logits[a] - logits[b])
                teacher = targets["logits"][step - 1, first * 2 + i, : len(p["options"])].cuda()
                soft = F.softmax(teacher / 1.5, dim=-1)
                kd.append(
                    (teacher.argmax() == a).float()
                    * F.kl_div(F.log_softmax(logits / 1.5, dim=-1), soft, reduction="sum")
                    * 2.25
                )
            rank = F.softplus(1.0 - torch.stack(margins).reshape(-1, 2).mean(-1)).mean()
            loss = 0.25 * (
                0.75 * torch.stack(ce).mean() + 0.7 * rank + 0.3 * torch.stack(kd).mean()
            )
            loss.backward()
            total += float(loss.detach())
        ex = [(r["q"], r["image"], r["answer"]) for r in extras]
        pred, ids = m.batch(ex, supervised=True)
        loss = sum(
            w * F.cross_entropy(v, torch.tensor(a, device="cuda"))
            for w, v, a in zip((0.07, 0.12, 0.06), pred, ids)
        )
        loss.backward()
        total += float(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        factor = 0.2 + 0.8 * (1 + math.cos(math.pi * step / STEPS)) / 2
        for g, lr in zip(opt.param_groups, (0.0003, 0.00012, 0.0002)):
            g["lr"] = lr * factor
        opt.step()
        if step == 1 or step % 16 == 0:
            log(out, "update", step=step, total=STEPS, loss=total, grad_norm=float(norm))
        if step % 64 == 0:
            v = measure(m, dev)
            atomic(out / f"dev_{step}.json", v)
            metric = v["correct"] - 0.5 * v["shuffled"]
            ck = dict(
                step=step,
                parent=m.binding,
                classes=num_classes,
                adapter=m.state.state_dict(),
                teacher=targets["teacher"],
            )
            if metric > best:
                save(weights / "best.pt", ck)
                best = metric
            save(weights / "last.pt", dict(**ck, optimizer=opt.state_dict(), best_metric=best))
            log(out, "validation", step=step, correct=v["correct"], shuffled=v["shuffled"])
            write_status()
    ck = torch.load(weights / "best.pt", map_location="cpu", weights_only=True)
    freeze(
        out / "selection.json",
        dict(
            step=ck["step"],
            sha256=sha(weights / "best.pt"),
            parent=m.binding,
            seed=42,
            teacher_training_weights=targets["teacher"],
            dev_selection_score=best,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["R2", "R5", "R6"], required=True)
    p.add_argument("--teacher", action="store_true")
    a = p.parse_args()
    (collect_teacher if a.teacher else train)(a.method)
