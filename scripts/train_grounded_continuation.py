"""Resume from an immutable final Giga checkpoint, updating its visual MLP only."""

import argparse
import functools
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.nn import functional as F
from transformers import DynamicCache

from scripts.cache_grounded_continuation import CACHE
from scripts.prepare_grounded_continuation import BASE, OLD
from scripts.prepare_image_grounding_v1 import read, sha, atomic
from src.eval.research_final_benchmark_v1 import FinalCheckpointVLM
from src.model.grounded_continuation import group_frozen_experts
from src.model.research_moe import set_modality_mask

RUN = ROOT / "runs/research/grounded_continuation_v1"
STEPS = 256
INTERVAL = 64


def prompt(q, options):
    return (
        "Question: "
        + q
        + "\nOptions:\n"
        + "".join(f"{chr(65 + i)}. {v}\n" for i, v in enumerate(options))
        + "Please select the correct answer from the options above. \n"
    )


@functools.lru_cache(7000)
def feature(rgb):
    return torch.load(CACHE / (rgb + ".pt"), weights_only=True)


def paired_examples(pair):
    question = prompt(pair["q"], pair["options"])
    return [
        (question, h, chr(65 + t)) for h, t in zip(pair["images"], pair["targets"], strict=True)
    ]


class GroundedModel:
    feature = staticmethod(feature)

    def __init__(self, method):
        job = next(j for j in read(OLD / "protocol.json")["models"] if j["method"] == method)
        self.parent = FinalCheckpointVLM(ROOT / job["run"])
        self.model = self.parent.model
        self.binding = self.parent.loading["checkpoint_sha256"]
        assert self.binding == job["checkpoint_sha256"]
        self.projector = self.model.projector
        self.proof = group_frozen_experts(self.model)
        self.tok = self.model.tokenizer
        self.embed = self.model.base.get_input_embeddings()
        self.rms = self.embed.weight[1000:51000:7].detach().float().square().mean().sqrt()
        self.options = self.ids("A") + self.ids("B") + self.ids("C") + self.ids("D")
        assert len(self.options) == 4
        self.end = 128001
        self.projector.requires_grad_(True)
        before, _ = self.parts("reference")
        self.prefix_ids = self.ids(before)
        self.refresh_prefix()

    def refresh_prefix(self):
        ids = torch.tensor([self.prefix_ids], device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.set_mask(
                torch.zeros_like(ids, dtype=torch.bool), torch.ones_like(ids, dtype=torch.bool)
            )
            cache = self.model.base.model(input_ids=ids, use_cache=True).past_key_values
            self.prefix = [(layer.keys.detach(), layer.values.detach()) for layer in cache.layers]

    def ids(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def parts(self, q):
        marker = "[RESEARCH_IMAGE]"
        template = self.tok.apply_chat_template(
            [dict(role="user", content=marker + "\n" + q)],
            tokenize=False,
            add_generation_prompt=True,
        )
        before, after = template.split(marker)
        return before, after

    @functools.lru_cache(20000)
    def suffix(self, q):
        before, after = self.parts(q)
        if self.ids(before) != self.prefix_ids:
            raise ValueError("Nonconstant template prefix")
        return self.ids(after)

    @functools.lru_cache(8000)
    def text_suffix(self, question):
        prompt = self.tok.apply_chat_template(
            [dict(role="user", content=question)], tokenize=False, add_generation_prompt=True
        )
        if "[RESEARCH_IMAGE]" in prompt or "[BENCHMARK_IMAGE_" in prompt:
            raise ValueError("Unexpected image marker in a text-only question")
        tokens = self.ids(prompt)
        if tokens[: len(self.prefix_ids)] != self.prefix_ids:
            raise ValueError("Text-only chat template differs from the cached system prefix")
        return tokens[len(self.prefix_ids) :]

    def set_mask(self, visual, valid):
        if self.model.wrappers:
            set_modality_mask(self.model.base, visual, valid)

    def visual(self, features):
        y = self.projector(features.float())
        return (F.normalize(y.float(), dim=-1) * self.rms * math.sqrt(y.shape[-1])).to(
            self.embed.weight.dtype
        )

    def batch(self, examples, *, supervised=False, complete_prefix=False, generation_state=False):
        # Per-row likelihoods at the actual next-token positions, with right padding.
        tensors = []
        targets = []
        positions = []
        lengths = []
        has_image = examples[0][1] is not None
        if any((h is not None) != has_image for _, h, _ in examples):
            raise ValueError("Evaluate one intervention per batch")
        concept_counts = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if has_image:
                visual = self.visual(torch.stack([self.feature(h) for _, h, _ in examples]).cuda())
            for i, (q, h, answer) in enumerate(examples):
                suffix = self.suffix(q) if has_image else self.text_suffix(q)
                concepts = (
                    self.scene_tokens(h) if has_image and hasattr(self, "scene_tokens") else []
                )
                concept_counts.append(len(concepts))
                suffix = concepts + suffix
                target = (self.ids(answer) + [self.end]) if supervised else []
                tail = torch.tensor(suffix + target[:-1], device="cuda", dtype=torch.long)
                parts = [self.embed(tail)]
                if has_image:
                    parts.insert(0, visual[i])
                if complete_prefix:
                    parts.insert(0, self.embed(torch.tensor(self.prefix_ids, device="cuda")))
                x = torch.cat(parts)
                tensors.append(x)
                positions.append(len(x) - max(1, len(target)))
                targets.append(target)
                lengths.append(len(x))
            maximum = max(lengths)
            xs = torch.stack([F.pad(x, (0, 0, 0, maximum - len(x))) for x in tensors])
            column = torch.arange(maximum, device="cuda")[None, :]
            valid = column < torch.tensor(lengths, device="cuda")[:, None]
            start = len(self.prefix_ids) if complete_prefix else 0
            visual_count = visual.shape[1] if has_image else 0
            image_mask = valid & (column >= start) & (column < start + visual_count)
            self.set_mask(image_mask, valid)
            if generation_state:
                self.last_prefill = []
                for i, (q, _, _) in enumerate(examples):
                    if not has_image:
                        reference = self.embed(torch.tensor(self.text_suffix(q), device="cuda"))
                        if not torch.equal(xs[i, : lengths[i]], reference):
                            raise ValueError(
                                "Actual text-only embeddings differ from native text embeddings"
                            )
                    self.last_prefill.append(
                        dict(
                            visual_tokens=int(image_mask[i].sum()),
                            image_derived_text_tokens=concept_counts[i],
                            native_text_only_verified=not has_image,
                        )
                    )
            cache = None
            mask = valid
            if not complete_prefix:
                n = len(examples)
                cache = DynamicCache(
                    ((k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1)) for k, v in self.prefix)
                )
                mask = F.pad(valid, (len(self.prefix_ids), 0), value=True)
            hidden = self.model.base.model(
                inputs_embeds=xs,
                attention_mask=mask,
                past_key_values=cache,
                use_cache=cache is not None,
            ).last_hidden_state
            selected = [
                hidden[i, pos : pos + max(1, len(target))]
                for i, (pos, target) in enumerate(zip(positions, targets))
            ]
            logits = self.model.base.lm_head(torch.cat(selected)).float()
        outputs = logits.split([len(x) for x in selected])
        if generation_state:
            return outputs, cache, mask
        return outputs, targets

    @torch.no_grad()
    def predict(self, examples, batch_size=16):
        out = []
        for i in range(0, len(examples), batch_size):
            logits, _ = self.batch(examples[i : i + batch_size])
            for logit in logits:
                first = logit[0]
                token = int(first.argmax())
                out.append(
                    dict(
                        token=token,
                        decoded=self.tok.decode([token]),
                        choice_logits=first[self.options].tolist(),
                    )
                )
        return out

    def train_update(self, pairs, extra, optimizer):
        examples = [r for p in pairs for r in paired_examples(p)]
        examples.extend((r["q"], r["image"], r["answer"]) for r in extra)
        logits, targets = self.batch(examples, supervised=True)
        # Each answer gets one vote irrespective of length. EOT has a smaller weight.
        losses = []
        margins = []
        for i, (v, ids) in enumerate(zip(logits, targets)):
            per = F.cross_entropy(v, torch.tensor(ids, device="cuda"), reduction="none")
            losses.append(per[:-1].mean() + 0.15 * per[-1])
            if i < 2 * len(pairs):
                j = pairs[i // 2]["targets"][i % 2]
                margins.append(
                    v[0, self.options[j]] - v[0, self.options[pairs[i // 2]["targets"][1 - i % 2]]]
                )
        ce = torch.stack(losses).mean()
        pair_loss = F.softplus(1 - torch.stack(margins).reshape(-1, 2).mean(-1)).mean()
        objective = ce + 0.5 * pair_loss
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.projector.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        return dict(
            loss=objective.item(),
            answer_ce=ce.item(),
            paired_loss=pair_loss.item(),
            grad_norm=norm.item(),
        )


def measure(model, pairs):
    examples = [r for p in pairs for r in paired_examples(p)]
    pred = model.predict(examples)
    results = []
    for i, p in enumerate(pairs):
        for j in (0, 1):
            out = pred[2 * i + j]
            foreign = pred[2 * i + 1 - j]

            def score(x):
                return x["decoded"].strip() == chr(65 + p["targets"][j])

            results.append(
                dict(
                    id=p["ids"][j],
                    pair=i,
                    image=p["images"][j],
                    foreign=p["images"][1 - j],
                    question=p["q"],
                    options=p["options"],
                    target=chr(65 + p["targets"][j]),
                    prediction=out["decoded"],
                    foreign_prediction=foreign["decoded"],
                    correct=int(score(out)),
                    shuffled=int(score(foreign)),
                )
            )
    return dict(
        correct=sum(r["correct"] for r in results) / len(results),
        shuffled=sum(r["shuffled"] for r in results) / len(results),
        rows=results,
    )


def log(directory, event, **data):
    row = dict(time=time.time(), event=event, **data)
    with (directory / "progress.jsonl").open("a") as out:
        out.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def load_best(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["parent"] != model.binding:
        raise ValueError("Wrong parent for projector")
    model.projector.load_state_dict(state["projector"])
    return state["step"]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--method", required=True, choices=["R2", "R5", "R6"])
    args = parser.parse_args()
    out = BASE / args.method
    out.mkdir(exist_ok=True)
    weights = RUN / args.method
    weights.mkdir(parents=True, exist_ok=True)
    train, dev, test = (read(BASE / (s + ".json")) for s in ("train", "dev", "test"))
    extra = read(BASE / "train_qa.json")
    torch.manual_seed(42)
    log(out, "loading", method=args.method)
    model = GroundedModel(args.method)
    torch.set_num_threads(3)
    params = list(model.projector.parameters())
    optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
    assert sum(p.numel() for p in model.model.parameters() if p.requires_grad) == sum(
        p.numel() for p in params
    )
    config = dict(
        method=args.method,
        parent=model.binding,
        steps=STEPS,
        seed=42,
        lr=3e-4,
        trainable="projector only",
        trainable_parameters=sum(p.numel() for p in params),
        prefix=len(model.prefix_ids),
        data=sha(BASE / "data_manifest.json"),
        grid=[4, 4],
        rms=float(model.rms),
        pair_examples_per_step=12,
        open_qa_per_step=4,
        selection="maximum validation correct minus shuffled",
    )
    if (out / "config.json").exists() and read(out / "config.json") != config:
        raise ValueError("Training config differs from existing run")
    atomic(out / "config.json", config)
    dev = dev[:64]
    last = weights / "last.pt"
    best = weights / "best.pt"
    best_metric = -2
    start = 0
    if last.exists():
        ck = torch.load(last, weights_only=True, map_location="cpu")
        if ck["parent"] != model.binding:
            raise ValueError("Wrong resume parent")
        model.projector.load_state_dict(ck["projector"])
        optimizer.load_state_dict(ck["optimizer"])
        start = ck["step"]
        best_metric = ck["best_metric"]
    if not start:
        sample = paired_examples(dev[0])
        with torch.no_grad():
            cached = model.batch(sample)[0]
            full = model.batch(sample, complete_prefix=True)[0]
            diff = max(
                (a[:, model.options] - b[:, model.options]).abs().max().item()
                for a, b in zip(cached, full)
            )
            if diff > 1.5:
                raise ValueError(f"Prefix-cache mismatch {diff}")
            raw = model.projector(feature(sample[0][1]).cuda().float())
        atomic(
            out / "path_check.json",
            dict(
                prefix_option_logit_max_diff=diff,
                max_relative_expert_error=max(model.proof),
                native_text_rms=float(model.rms),
                old_projector_pooled_rms=float(raw.float().square().mean().sqrt()),
            ),
        )
        before = measure(model, dev)
        atomic(out / "before_dev.json", before)
        log(out, "before", **{k: v for k, v in before.items() if k != "rows"})
    for step in range(start + 1, STEPS + 1):
        rng = random.Random(42 + step)
        lr = 3e-4 * (0.25 + 0.75 * (1 + math.cos(math.pi * (step - 1) / STEPS)) / 2)
        optimizer.param_groups[0]["lr"] = lr
        stats = model.train_update(rng.sample(train, 6), rng.sample(extra, 4), optimizer)
        if step == 1 or step % 8 == 0:
            log(out, "update", step=step, total=STEPS, lr=lr, **stats)
        if step % INTERVAL == 0:
            measured = measure(model, dev)
            atomic(out / f"dev_{step}.json", measured)
            value = measured["correct"] - measured["shuffled"]
            state = dict(parent=model.binding, step=step, projector=model.projector.state_dict())
            if value > best_metric:
                save(best, state)
                best_metric = value
            save(last, dict(**state, optimizer=optimizer.state_dict(), best_metric=best_metric))
            log(
                out,
                "validation",
                step=step,
                correct=measured["correct"],
                shuffled=measured["shuffled"],
            )
    step = load_best(model, best)
    atomic(out / "test.json", measure(model, test))
    atomic(
        out / "training_complete.json",
        dict(
            step=STEPS,
            selected_step=step,
            best_sha256=sha(best),
            parent=model.binding,
            test_pairs=len(test),
        ),
    )
    log(out, "completed", selected_step=step)


if __name__ == "__main__":
    main()
