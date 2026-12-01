"""Matched-budget Giga R3/R5 routing trial. Run each arm in a separate process."""

import argparse
from contextlib import contextmanager
import fcntl
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn import functional as F
from scripts.prepare_grounded_continuation import BASE, DATA
from scripts.prepare_image_grounding_v1 import atomic, freeze, read, sha
from scripts.train_grounded_continuation import paired_examples, save, log
from src.dataset.vision_cache import ensure_disk_space
from src.eval.research_benchmark_model_v1 import prepare_interleaved
from src.eval.research_final_benchmark_v1 import FinalCheckpointVLM
from src.model.grounded_continuation import group_frozen_experts
from src.model.research_additive_visual_v1 import set_modality_mask
from src.model.research_route_refinement import install

OUT = ROOT / "research_results/route_refinement_v1"
RUN = ROOT / "runs/research/route_refinement_v1"
R3 = ROOT / "runs/research/detection_mix_v1/giga31__qwen25__R3__detection_mix_v1"
STEPS = 32
SEED = 42


@contextmanager
def single_writer(method, arm, task):
    folder = RUN / method / arm
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f".{task}.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def disjoint(pairs, limit):
    seen = set()
    selected = []
    for p in pairs:
        a, b = p["images"]
        if a != b and a not in seen and b not in seen:
            selected.append(p)
            seen.update((a, b))
        if len(selected) == limit:
            break
    if len(selected) != limit:
        raise ValueError("Too few independent pairs")
    return selected


def data():
    def sample(split, limit):
        pool = read(BASE / (split + ".json"))
        random.Random(SEED).shuffle(pool)
        return disjoint(pool, limit)

    splits = {
        "train": sample("train", 2 * STEPS + 8),
        "dev": sample("dev", 24),
        "test": sample("test", 40),
    }
    hashes = [{h for p in v for h in p["images"]} for v in splits.values()]
    if any(a & b for i, a in enumerate(hashes) for b in hashes[i + 1 :]):
        raise ValueError("RGB overlap across splits")
    return splits


class NativeR3:
    """Right-padded native prefills. Positions before padding match singleton inference."""

    def __init__(self):
        self.parent = FinalCheckpointVLM(R3)
        self.binding = self.parent.loading["checkpoint_sha256"]
        self.model = self.parent.model
        self.tok = self.model.tokenizer
        layers = [
            SimpleNamespace(mlp=getattr(l.mlp, "original", l.mlp))
            for l in self.model.base.model.layers
        ]
        group_frozen_experts(
            SimpleNamespace(base=SimpleNamespace(model=SimpleNamespace(layers=layers)))
        )
        self.options = [self.tok.encode(c, add_special_tokens=False)[0] for c in "ABCD"]

    def refresh_prefix(self):
        pass  # Native R3's visual blocks attend to the entire system prefix.

    def batch(self, examples):
        items = []
        for q, h, _ in examples:
            message = [dict(type="image", value=str(DATA / (h + ".jpg")))] if h else []
            message.append(dict(type="text", value=q))
            items.append(prepare_interleaved(self.model, message, 1))
        lengths = [p["prefill_tokens"] for p in items]
        maximum = max(lengths)

        def pad(key):
            vals = [p[key][0] for p in items]
            return torch.stack(
                [
                    F.pad(v, ((0, 0) if v.ndim == 2 else ()) + (0, maximum - n))
                    for v, n in zip(vals, lengths, strict=True)
                ]
            )

        x = pad("inputs_embeds")
        valid = pad("attention_mask")
        set_modality_mask(self.model.base, pad("modality_mask"), valid)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.model.base.model(
                inputs_embeds=x, attention_mask=valid, use_cache=False
            ).last_hidden_state
            index = torch.tensor(lengths, device=h.device) - 1
            logits = self.model.base.lm_head(
                h[torch.arange(len(items), device=h.device), index]
            )
        return logits.float().unsqueeze(1), None


def load_parent(method):
    if method == "R3":
        model = NativeR3()
        return model, model.binding
    from scripts.train_spatial_grounding import restore_spatial

    return restore_spatial(method)


def snapshot_routes(layers, counts):
    for i, layer in enumerate(layers):
        observed = layer._diagnostic_counts
        if observed is not None:
            counts[i] += observed.detach().cpu()


@torch.no_grad()
def evaluate(model, pairs, layers=()):
    model.refresh_prefix()
    predictions = []
    counts = [
        torch.zeros(2, l.old_count + l.added_count, dtype=torch.long) for l in layers
    ]
    for p in pairs:
        examples = paired_examples(p)
        out, _ = model.batch(examples)
        pred = [model.tok.decode([int(v[0].argmax())]).strip() for v in out]
        gold = [ex[2] for ex in examples]
        predictions.append(
            dict(ids=p["ids"], images=p["images"], gold=gold, prediction=pred)
        )
        snapshot_routes(layers, counts)
    total = 2 * len(pairs)
    correct = sum(
        a == b for r in predictions for a, b in zip(r["prediction"], r["gold"])
    )
    shuffled = sum(
        a == b for r in predictions for a, b in zip(r["prediction"][::-1], r["gold"])
    )
    return dict(
        n=total,
        correct=correct,
        shuffled=shuffled,
        gain=(correct - shuffled) / total,
        predictions=predictions,
        routes=[c.tolist() for c in counts],
    )


@torch.no_grad()
def calibrate(model, layers, pairs):
    for layer in layers:
        layer.calibration_samples = []
    for p in pairs:
        model.batch(paired_examples(p))
    for layer in layers:
        # One calibration constant per layer shared by all eight new heads and both modalities.
        # Roughly 20% of train suffix positions can admit a new expert at the initial boundary.
        if hasattr(layer, "fit_admission"):
            layer.fit_admission()
            continue
        layer.admission.copy_(
            torch.quantile(torch.cat(layer.calibration_samples).float(), 0.20)
        )
        layer.calibration_samples = None
    model.refresh_prefix()


def restore_routing(method, revision="selected"):
    """Restore the selected Giga revision; without a finished trial retain its parent."""
    if method not in ("R3", "R5") or revision not in (
        "parent",
        "selected",
        "candidate",
        "control",
        "content",
    ):
        raise ValueError("Unsupported routing revision")
    if revision == "content" and method != "R5":
        raise ValueError("Only R5 supports calibrated common top-k")
    model, parent = load_parent(method)
    chosen_sha = None
    receipt = OUT / method / "selection.json"
    if revision == "selected":
        if not receipt.is_file():
            return model, parent
        selected = read(receipt)
        if selected["parent"] != parent:
            raise ValueError("Selected routing parent changed")
        revision = selected["selected"]
        chosen_sha = selected["selected_sha256"]
    if revision == "parent":
        if chosen_sha is not None and chosen_sha != parent:
            raise ValueError("Selected parent SHA changed")
        return model, parent
    path = RUN / method / revision / "best.pt"
    proof = read(OUT / method / revision / "completed.json")
    digest = sha(path)
    if chosen_sha is not None and chosen_sha != digest:
        raise ValueError("Selected delta SHA changed")
    expected = dict(
        parent=parent,
        method=method,
        arm=revision,
        protocol_sha=sha(
            OUT
            / ("content_protocol.json" if revision == "content" else "protocol.json")
        ),
    )
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (
        ck["binding"] != expected
        or ck["step"] != proof["step"]
        or digest != proof["sha256"]
    ):
        raise ValueError("Routing checkpoint does not match its evaluation receipt")
    state, _ = install(
        model.model,
        method,
        refined=revision in ("candidate", "content"),
        content=revision == "content",
    )
    state.load_state_dict(ck["delta"], strict=True)
    model.model.requires_grad_(False).eval()
    model.refresh_prefix()
    return model, digest


def main(method, arm):
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    out, weights = OUT / method / arm, RUN / method / arm
    out.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    ensure_disk_space(weights, 2 * 1024**3, 32 * 1024**3)
    splits = data()
    freeze(OUT / "splits.json", splits)
    protocol = dict(
        seed=SEED,
        steps=STEPS,
        layers="last four MoE layers",
        pairs_per_step=2,
        lr_delta=0.0003,
        lr_router=0.00015,
        lr_gates=0.02,
        validation_steps=[16, 32],
        train_calibration_pairs=8,
        admission_quantile=0.20,
        task="GQA balanced image pairs, first unrestricted greedy token equals gold letter",
        selection="maximize dev correct-shuffled then correct, earliest on tie",
        promote="strictly beat parent and matched control on dev grounding gain and heldout gain; no lower heldout correct",
        splits_sha=sha(OUT / "splits.json"),
    )
    freeze(OUT / "protocol.json", protocol)
    protocol_path = OUT / "protocol.json"
    if arm == "content":
        if method != "R5":
            raise ValueError("Content-aware admission is an R5 trial")
        protocol_path = OUT / "content_protocol.json"
        freeze(
            protocol_path,
            dict(
                **protocol,
                fit="unit hidden-state visual/text centroids, interpolate selection gaps at q30/q01; only train tokens labelled",
                fresh_split="all 200 pairs of direct_grounding_v1/fresh_test.json",
                fresh_sha=sha(
                    ROOT / "research_results/direct_grounding_v1/fresh_test.json"
                ),
                release="strict dev improvement over parent and matched control; frozen fresh full-answer gain beats parent, control, static bias; no lower correct accuracy; public combined correct and grounding at least parent",
            ),
        )
    if (out / "completed.json").exists():
        return
    log(out, "loading", method=method, arm=arm)
    m, parent = load_parent(method)
    m.model.requires_grad_(False).eval()
    ref = arm in ("candidate", "content")
    binding = dict(
        parent=parent, method=method, arm=arm, protocol_sha=sha(protocol_path)
    )
    state = layers = None
    if arm != "parent":
        torch.manual_seed(SEED)
        state, layers = install(m.model, method, refined=ref, content=arm == "content")
        if method == "R5" and ref:
            calibrate(m, layers, splits["train"][:8])
            log(
                out,
                "calibrated",
                bias=[
                    l.admission_levels.tolist()
                    if arm == "content"
                    else float(l.admission)
                    for l in layers
                ],
            )
        groups = {"delta": [], "router": [], "gates": []}
        for name, p in state.named_parameters():
            key = (
                "router"
                if ".router." in name
                else "gates"
                if name.endswith((".gates", ".mix"))
                else "delta"
            )
            groups[key].append(p)
        opt = torch.optim.AdamW(
            [dict(params=v, lr=protocol["lr_" + k]) for k, v in groups.items() if v],
            weight_decay=0.0,
        )
        start, best = 0, (-float("inf"), -1)
        last = weights / "last.pt"
        if last.exists():
            ck = torch.load(last, map_location="cpu", weights_only=True)
            if ck["binding"] != binding:
                raise ValueError("Resume binding mismatch")
            start, best = ck["step"], tuple(ck["best"])
            state.load_state_dict(ck["delta"])
            opt.load_state_dict(ck["optimizer"])
        for step in range(start + 1, STEPS + 1):
            pairs = splits["train"][8 + 2 * (step - 1) : 8 + 2 * step]
            examples = [r for p in pairs for r in paired_examples(p)]
            if method == "R5":
                # Current weights must produce the system prefix as well.
                m.refresh_prefix()
            out_logits, _ = m.batch(examples)
            logits = torch.stack([v[0] for v in out_logits])
            target = torch.tensor(
                [m.options[ord(r[2]) - 65] for r in examples], device=logits.device
            )
            own = logits.gather(1, target[:, None]).flatten()
            other = logits.gather(
                1, target.reshape(-1, 2).flip(1).reshape(-1, 1)
            ).flatten()
            loss = (
                F.cross_entropy(logits, target)
                + 0.5 * F.softplus(1 - (own - other).reshape(-1, 2).mean(1)).mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                state.parameters(), 1.0, error_if_nonfinite=True
            )
            if step == 1:
                log(
                    out,
                    "gradients",
                    norms={
                        k: sum(
                            float(p.grad.float().norm())
                            for p in ps
                            if p.grad is not None
                        )
                        for k, ps in groups.items()
                    },
                )
            opt.step()
            if step % 4 == 0:
                log(
                    out,
                    "training",
                    step=step,
                    loss=float(loss.detach()),
                    gradient=float(norm),
                )
            if step in protocol["validation_steps"]:
                result = evaluate(m, splits["dev"], layers if method == "R5" else ())
                atomic(out / f"dev_{step}.json", result)
                quality = result["gain"], result["correct"]
                if quality > best:
                    best = quality
                    save(
                        weights / "best.pt",
                        dict(binding=binding, step=step, delta=state.state_dict()),
                    )
                log(
                    out,
                    "dev",
                    step=step,
                    correct=result["correct"],
                    shuffled=result["shuffled"],
                )
            if step % 4 == 0:
                save(
                    last,
                    dict(
                        binding=binding,
                        step=step,
                        best=best,
                        delta=state.state_dict(),
                        optimizer=opt.state_dict(),
                    ),
                )
        ck = torch.load(weights / "best.pt", map_location="cpu", weights_only=True)
        state.load_state_dict(ck["delta"])
        selected = dict(step=ck["step"], sha256=sha(weights / "best.pt"))
    else:
        selected = dict(step=0, sha256=parent)
        if method == "R5":
            from src.model.research_moe import iter_research_moe

            layers = list(iter_research_moe(m.model.base))[-4:]
    for split in ("dev", "test"):
        result = evaluate(m, splits[split], layers if method == "R5" else ())
        atomic(out / f"{split}.json", result)
        log(
            out,
            split,
            correct=result["correct"],
            shuffled=result["shuffled"],
            n=result["n"],
        )
    atomic(out / "completed.json", dict(**binding, **selected))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("method", choices=["R3", "R5"])
    p.add_argument("arm", choices=["parent", "candidate", "control", "content"])
    a = p.parse_args()
    with single_writer(a.method, a.arm, "train"):
        main(a.method, a.arm)
