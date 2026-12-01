"""Train the vision side of a transplanted R5 spatial prefix under native R3."""

import os
import tempfile

import torch
from torch import nn
from torch.nn import functional as F

from scripts.cache_spatial_grounding import CACHE, feature, pack
from scripts.prepare_grounded_continuation import DATA
from scripts.prepare_image_grounding_v1 import atomic, read, sha
from scripts.r3_bridge_trial import DONOR, DONOR_SHA, OUT, PARENT, ROOT, RUN, STEPS
from scripts.train_direct_grounding import DirectBridge
from scripts.train_grounded_continuation import paired_examples, save
from scripts.train_route_refinement import NativeR3, evaluate
from scripts.train_spatial_grounding import spatial_prefix
from src.dataset.vision_cache import ensure_disk_space, image_content_hash
from src.eval.research_benchmark_model_v1 import prepare_interleaved
from src.model.research_additive_visual_v1 import set_modality_mask


class SpatialCache:
    def __init__(self, extractor):
        self.extractor = extractor

    def get_many(self, paths, encode):
        result = []
        for path in paths:
            rgb = image_content_hash(path)
            if not (CACHE / (rgb + ".pt")).is_file():
                CACHE.mkdir(parents=True, exist_ok=True)
                ensure_disk_space(CACHE, 600_000, 32 * 2**30)
                with torch.inference_mode():
                    (item,) = self.extractor.encode_paths([path])
                    value = pack(item)
                # Concurrent queries may encode the same new photo.
                with tempfile.NamedTemporaryFile(dir=CACHE, suffix=".tmp") as tmp:
                    torch.save(value, tmp.name)
                    try:
                        os.link(tmp.name, CACHE / (rgb + ".pt"))
                    except FileExistsError:
                        pass
            result.append(feature(rgb))
        return result


class TransferredBridge(nn.Module):
    def __init__(self, projector, embedding, tensors):
        super().__init__()
        self.projector = projector.float()
        hidden = embedding.weight.shape[-1]
        self.bridge = DirectBridge(tensors["bridge.log_prior"].numel(), hidden).cuda()
        self.fine = nn.ParameterDict(
            {"gates": nn.Parameter(torch.zeros(4, device="cuda"))}
        )
        self.register_buffer(
            "rms",
            embedding.weight[1000:51000:7].detach().float().square().mean().sqrt(),
            persistent=False,
        )
        self.dtype = embedding.weight.dtype
        self.load_state_dict(
            {k: v for k, v in tensors.items() if not k.startswith("attention.")},
            strict=True,
        )

    def forward(self, features):
        if tuple(features.shape) != (80, 3584):
            raise ValueError("Expected 4x4 and 8x8 Qwen grids")
        return spatial_prefix(
            features.unsqueeze(0),
            self.projector,
            self.bridge,
            self.fine["gates"],
            self.rms,
            self.dtype,
        )[0]

    def enable_training(self):
        self.requires_grad_(True)
        self.bridge.recognizer.requires_grad_(False)
        self.eval()  # preserve the donor recognizer's deterministic inference path

    def parameters_for_delta(self):
        return {
            k: p
            for k, p in self.named_parameters()
            if not k.startswith("bridge.recognizer.")
        }

    def delta(self):
        return {k: p.detach().cpu() for k, p in self.parameters_for_delta().items()}

    @torch.no_grad()
    def restore_delta(self, delta):
        expected = self.parameters_for_delta()
        if expected.keys() != delta.keys():
            raise ValueError("Missing or unexpected bridge parameter")
        for k, p in expected.items():
            if p.shape != delta[k].shape or p.dtype != delta[k].dtype:
                raise ValueError("Invalid trained bridge shape or dtype")
            p.copy_(delta[k])


def install_adapter(model):
    receipt = read(ROOT / "research_results/spatial_grounding_v2/R5/selection.json")
    if (
        model.binding != PARENT
        or sha(DONOR) != DONOR_SHA
        or receipt["sha256"] != DONOR_SHA
    ):
        raise ValueError("Unexpected R3 parent or vision donor")
    ck = torch.load(DONOR, mmap=True, map_location="cpu", weights_only=True)
    if ck["step"] != receipt["step"] or any(
        receipt[k] != v for k, v in ck["identity"].items()
    ):
        raise ValueError("Donor provenance mismatch")
    m = model.model
    m.projector = TransferredBridge(
        m.projector, m.base.get_input_embeddings(), ck["adapter"]
    )
    m.cache = SpatialCache(m.extractor)
    m.requires_grad_(False).eval()


def differentiable_logits(model, q, rgb, audit=False):
    m = model.model
    path = DATA / (rgb + ".jpg")
    if image_content_hash(path) != rgb:
        raise ValueError("Training image SHA differs")
    prepared = prepare_interleaved(
        m, [{"type": "image", "value": str(path)}, {"type": "text", "value": q}], 1
    )
    mask, valid = prepared["modality_mask"], prepared["attention_mask"]
    indices = torch.where(mask[0])[0]
    start = int(indices[0])
    if len(indices) != 66 or int(indices[-1]) != start + 65:
        raise ValueError("Native R3 path lost spatial tokens")
    original = prepared["inputs_embeds"].detach()
    set_modality_mask(m.base, mask, valid)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        visual = m.projector(feature(rgb).cuda().float())
        if audit and not torch.equal(visual.detach(), original[0, start : start + 66]):
            raise ValueError("Gradient input differs from ordinary native inference")
        x = torch.cat(
            [original[:, :start], visual.unsqueeze(0), original[:, start + 66 :]], 1
        )
        h = m.base.model(
            inputs_embeds=x, attention_mask=valid, use_cache=False
        ).last_hidden_state
        return m.base.lm_head(h[:, -1]).float()


def train():
    ensure_disk_space(RUN, 2**30, 32 * 2**30)
    if (OUT / "training.json").is_file():
        receipt = read(OUT / "training.json")
        if (
            receipt["trained_steps"] == STEPS
            and sha(RUN / "best.pt") == receipt["sha256"]
        ):
            ck = torch.load(
                RUN / "best.pt", weights_only=True, map_location="cpu", mmap=True
            )
            if (
                ck["protocol"] == sha(OUT / "protocol.json")
                and ck["step"] == receipt["step"]
            ):
                print("Reusing completed training", receipt["step"], flush=True)
                return
        raise ValueError("Published training receipt differs from the checkpoint")
    model = NativeR3()
    install_adapter(model)
    module = model.model.projector
    module.enable_training()
    trainable = module.parameters_for_delta()
    if {id(p) for p in model.model.parameters() if p.requires_grad} != {
        id(p) for p in trainable.values()
    }:
        raise RuntimeError("Unexpected trainable weights outside the bridge")
    splits = read(OUT / "splits.json")
    key = sha(OUT / "protocol.json")
    optimizer = torch.optim.AdamW(
        trainable.values(), lr=read(OUT / "protocol.json")["lr"], weight_decay=0.01
    )
    last, best = RUN / "last.pt", RUN / "best.pt"
    history, best_key, start = [], None, 0
    if last.is_file():
        ck = torch.load(last, weights_only=True, map_location="cpu")
        if ck["protocol"] != key:
            raise ValueError("Training protocol changed")
        module.restore_delta(ck["delta"])
        optimizer.load_state_dict(ck["optimizer"])
        start, history, best_key = ck["step"], ck["history"], ck["best_key"]
        del ck
    for i in range(start, STEPS):
        examples = paired_examples(splits["train"][i])
        if examples[0][0] != examples[1][0] or examples[0][2] == examples[1][2]:
            raise ValueError("Invalid paired supervision")
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        for j, (q, h, target) in enumerate(examples):
            pred = differentiable_logits(model, q, h, audit=i == 0)
            a = model.options[ord(target) - 65]
            b = model.options[ord(examples[1 - j][2]) - 65]
            loss = (
                F.cross_entropy(pred, torch.tensor([a], device="cuda"))
                + 0.35 * F.softplus(1 - pred[0, a] + pred[0, b])
            ) / 2
            loss.backward()
            loss_value += float(loss.detach())
        norm = float(
            nn.utils.clip_grad_norm_(trainable.values(), 1, error_if_nonfinite=True)
        )
        if not norm or any(p.grad is None for p in trainable.values()):
            raise ValueError("Missing gradient in transferred bridge")
        optimizer.step()
        step = i + 1
        entry = {"step": step, "loss": loss_value, "gradient_norm": norm}
        if step in (16, 32, 48, 64):
            val = evaluate(model, splits["dev"])
            score = (val["correct"] - val["shuffled"], val["correct"])
            entry["dev"] = {k: v for k, v in val.items() if k != "routes"}
            if best_key is None or score > best_key:
                best_key = score
                save(best, {"protocol": key, "delta": module.delta(), "step": step})
        history.append(entry)
        if step % 8 == 0:
            save(
                last,
                {
                    "protocol": key,
                    "delta": module.delta(),
                    "step": step,
                    "history": history,
                    "best_key": best_key,
                    "optimizer": optimizer.state_dict(),
                },
            )
            atomic(OUT / "training_progress.json", {"step": step, "history": history})
            print(
                "R3 bridge",
                step,
                "loss",
                round(loss_value, 3),
                "dev best",
                best_key,
                flush=True,
            )
    selected = torch.load(best, mmap=True, map_location="cpu", weights_only=True)
    digest = sha(best)
    atomic(
        OUT / "training.json",
        {
            "sha256": digest,
            "step": selected["step"],
            "trained_steps": STEPS,
            "parent": PARENT,
            "donor": DONOR_SHA,
            "trainable": sum(p.numel() for p in trainable.values()),
            "parameter_names": list(trainable),
            "native_inference_input_exact": True,
            "history": history,
        },
    )


@torch.no_grad()
def select_generation():
    """Resolve the best/last shortlist on separate full-answer dev generations."""
    from collections import defaultdict

    from scripts.eval_route_refinement import message
    from src.eval.vlm_benchmark_runtime_v1 import check_harness

    check_harness()
    from vlmeval.dataset.utils.multiple_choice import extract_answer_from_item

    tag = sha(OUT / "selection_protocol.json")
    info = read(OUT / "training.json")
    if info.get("selection_protocol") == tag and sha(RUN / "best.pt") == info["sha256"]:
        return
    model = NativeR3()
    install_adapter(model)
    adapter = model.model.projector
    candidates = {}
    for file in (RUN / "best.pt", RUN / "last.pt"):
        ck = torch.load(file, map_location="cpu", mmap=True, weights_only=True)
        if ck["protocol"] != sha(OUT / "protocol.json"):
            raise ValueError("Wrong dev candidate protocol")
        candidates[ck["step"]] = {
            "protocol": ck["protocol"],
            "step": ck["step"],
            "delta": ck["delta"],
        }
    chosen, summaries = None, []
    split = read(OUT / "splits.json")["dev"]
    for step, ck in sorted(candidates.items()):
        adapter.restore_delta(ck["delta"])
        batches = defaultdict(list)
        for p in split:
            for i, (q, h, gold) in enumerate(paired_examples(p)):
                r = {
                    "id": p["ids"][i],
                    "pair": p["ids"],
                    "q": q,
                    "image": h,
                    "gold": gold,
                    "path": str(DATA / (h + ".jpg")),
                    "options": {chr(65 + j): t for j, t in enumerate(p["options"])},
                }
                batches[
                    prepare_interleaved(model.model, message(r), 64)["prefill_tokens"]
                ].append(r)
        responses = {}
        for group in batches.values():
            for i in range(0, len(group), 8):
                batch = group[i : i + 8]
                for r, pred in zip(
                    batch,
                    model.parent.generate_many([message(r) for r in batch]),
                    strict=True,
                ):
                    choice = extract_answer_from_item(
                        None,
                        dict(
                            question=r["q"],
                            prediction=pred["prediction"],
                            **r["options"],
                        ),
                        dataset_name="GQA_fresh",
                    )["opt"]
                    responses[r["id"]] = dict(
                        **r,
                        answer=pred["prediction"],
                        choice=choice,
                        token_ids=pred["generated_token_ids"],
                    )
        own = sum(r["choice"] == r["gold"] for r in responses.values())
        other = sum(
            responses[next(i for i in r["pair"] if i != r["id"])]["choice"] == r["gold"]
            for r in responses.values()
        )
        assert len(responses) == 2 * len(split)
        rank = (own - other, own, -step)
        if chosen is None or rank > chosen[0]:
            chosen = (rank, step)
        atomic(OUT / f"dev_step_{step}.json", list(responses.values()))
        summaries.append(
            {"step": step, "correct": own, "shuffled": other, "n": len(responses)}
        )
    step = chosen[1]
    if step != info["step"]:
        save(RUN / "best.pt", candidates[step])
    digest = sha(RUN / "best.pt")
    atomic(
        OUT / "training.json",
        dict(
            **{k: v for k, v in info.items() if k not in ("sha256", "step")},
            first_token_step=info["step"],
            step=step,
            sha256=digest,
            selection_protocol=tag,
            full_dev=summaries,
        ),
    )
    atomic(
        OUT / "weights.json",
        {
            str((RUN / "best.pt").relative_to(ROOT)): {
                "sha256": digest,
                "bytes": (RUN / "best.pt").stat().st_size,
            }
        },
    )
    print("Dev selection:", summaries, "selected step", step, flush=True)


@torch.no_grad()
def check_donor():
    """Replay the same donor grids through the complete R5 and the transplanted R3."""
    import gc

    from scripts.train_spatial_grounding import restore_spatial

    split = read(OUT / "splits.json")
    images = split["train"][0]["images"]
    source, digest = restore_spatial("R5")
    if digest != DONOR_SHA:
        raise ValueError("Wrong R5 model for numerical replay")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = [source.visual(feature(h).cuda()[None])[0].cpu() for h in images]
    donor_rms = float(source.rms)
    del source
    gc.collect()
    torch.cuda.empty_cache()
    model = NativeR3()
    install_adapter(model)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = [
            model.model.projector(feature(h).cuda().float()).cpu() for h in images
        ]
    errors = [
        (a.float() - b.float()).abs().max().item()
        for a, b in zip(actual, expected, strict=True)
    ]
    target_rms = float(model.model.projector.rms)
    if any(errors) or target_rms != donor_rms:
        raise ValueError(
            f"Transplanted visual input differs from donor: {errors} {target_rms} {donor_rms}"
        )
    atomic(
        OUT / "donor_replay.json",
        {
            "donor": DONOR_SHA,
            "parent": PARENT,
            "rgb": images,
            "shape": list(expected[0].shape),
            "max_abs_error": errors,
            "donor_embedding_rms": donor_rms,
            "r3_embedding_rms": target_rms,
        },
    )
    print("Exact donor replay", errors, flush=True)
