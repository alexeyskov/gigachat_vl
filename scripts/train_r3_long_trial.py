"""Three matched continuations sharing one frozen R3 backbone and a fixed transfer control."""

import collections
import copy
import functools
import hashlib
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from scripts.cache_spatial_grounding import feature
from scripts.prepare_grounded_continuation import BASE, DATA
from scripts.prepare_image_grounding_v1 import atomic, read, sha
from scripts.r3_bridge_trial import restore as restore_short
from scripts.r3_long_trial import (
    ARMS,
    DONOR_SHA,
    OUT,
    ROOT,
    RUN,
    SEED,
    eval_set,
    gqa_inputs,
    prepare_data,
)
from scripts.train_grounded_continuation import paired_examples, save
from scripts.train_semantic_continuation import vary
from src.dataset.vision_cache import ensure_disk_space, image_content_hash
from src.eval.research_benchmark_model_v1 import prepare_interleaved
from src.eval.vlm_benchmark_runtime_v1 import check_harness
from src.model.research_additive_visual_v1 import set_modality_mask

BLOCK = 128
BATCH_PAIRS = 2


class ResidualPrefix(nn.Module):
    def __init__(self, donor):
        super().__init__()
        self.donor = donor
        self.down = nn.Linear(1536, 32, bias=False, device="cuda")
        self.up = nn.Linear(32, 1536, bias=False, device="cuda")
        nn.init.zeros_(self.up.weight)

    def forward(self, features):
        original = self.donor(features)
        unit = F.layer_norm(original.float(), (original.shape[-1],))
        delta = self.up(F.gelu(self.down(unit))).float() * self.donor.rms
        return (original.float() + delta).to(original.dtype)


def create_arm(arm, donor):
    if arm == "residual":
        module = ResidualPrefix(donor)
    else:
        module = copy.deepcopy(donor)
        module.enable_training()
    module.eval()
    named = {k: p for k, p in module.named_parameters() if p.requires_grad}
    if not named:
        raise RuntimeError("All vision parameters frozen")
    return module, named


def deltas(named):
    return {k: p.detach().cpu() for k, p in named.items()}


@torch.no_grad()
def load_delta(named, tensors):
    if tensors.keys() != named.keys():
        raise ValueError("Long trial delta keys changed")
    for k, p in named.items():
        if p.shape != tensors[k].shape or p.dtype != tensors[k].dtype:
            raise ValueError("Long trial parameter mismatch")
        p.copy_(tensors[k])


def selected_model(which):
    status = read(OUT / "selection.json")
    arm = (
        status["deployment"]
        if which == "selected"
        else status["ranking"][{"finalist": 0, "runner_up": 1, "third": 2}[which]]
    )
    model, digest = restore_short("transfer")
    if arm == "transfer":
        return model, digest
    module, named = create_arm(arm, model.model.projector)
    path = RUN / arm / "best.pt"
    digest = sha(path)
    if digest != status["arms"][arm]["sha256"]:
        raise ValueError("Selected checkpoint SHA mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["identity"] != identity(arm)
        or state["step"] != status["arms"][arm]["step"]
    ):
        raise ValueError("Long trial checkpoint binding changed")
    load_delta(named, state["delta"])
    model.model.projector = module.requires_grad_(False).eval()
    return model, digest


def identity(arm):
    return dict(
        arm=arm,
        base_donor=DONOR_SHA,
        protocol=sha(OUT / "protocol.json"),
        data=sha(OUT / "data_ready.json"),
        recipe=sha(OUT / "training_recipe.json"),
    )


class TrainData:
    def __init__(self):
        extra = ROOT / "research_results/direct_grounding_v1"
        self.pairs = read(BASE / "train.json")
        self.open = read(BASE / "train_qa.json")
        self.facts = read(BASE / "spatial_pairs.json")
        self.scene = read(BASE / "scene_choices.json")
        self.relations = read(extra / "relations.json")
        self.options = collections.defaultdict(set)
        for row in self.open:
            self.options[row["q"]].add(row["answer"])
        eval_rgb = {
            h
            for pairs in read(OUT / "pairs.json").values()
            for p in pairs
            for h in p["images"]
        }
        train_rgb = {r["image"] for r in self.open}
        for pool in (self.pairs, self.facts, self.scene, self.relations):
            train_rgb.update(h for p in pool for h in p["images"])
        if train_rgb & eval_rgb:
            raise ValueError("Training image appears in heldout split")
        atomic(
            OUT / "training_data.json",
            dict(
                unique_rgb=len(train_rgb),
                GQA_pairs=len(self.pairs),
                GQA_open=len(self.open),
                spatial=len(self.facts),
                scene=len(self.scene),
                relations=len(self.relations),
                overlap_new_gqa=0,
                hashes={
                    p.name: sha(p)
                    for p in (
                        BASE / "train.json",
                        BASE / "train_qa.json",
                        BASE / "spatial_pairs.json",
                        BASE / "scene_choices.json",
                        extra / "relations.json",
                    )
                },
            ),
        )

    def examples(self, step):
        rng = random.Random(SEED * 1000000 + step)
        batch = []
        for slot in range(BATCH_PAIRS):
            if slot == 1 and step % 5 == 0:
                for row in rng.sample(self.open, 2):
                    batch.append((row["q"], row["image"], row["answer"], None))
                continue
            pool = (
                self.pairs
                if slot == 0 or step % 2 == 0
                else (self.scene, self.facts, self.relations)[step % 3]
            )
            pair = rng.choice(pool)
            pair = vary(pair, self.options, rng) if len(pair["options"]) <= 2 else pair
            ex = paired_examples(pair)
            for j, (q, h, letter) in enumerate(ex):
                batch.append((q, h, "Answer: " + letter, "Answer: " + ex[1 - j][2]))
        return batch


class Prefill:
    def __init__(self, m):
        self.model = m
        self.embed = m.model.base.get_input_embeddings()
        self.end = 128001
        self.verified = set()

    @functools.lru_cache(8192)
    def ids(self, s):
        return self.model.tok.encode(s, add_special_tokens=False)

    @functools.lru_cache(8192)
    def parts(self, q):
        marker = "[BENCHMARK_IMAGE_0]"
        rendered = self.model.tok.apply_chat_template(
            [dict(role="user", content=marker + "\n" + q)],
            tokenize=False,
            add_generation_prompt=True,
        )
        before, after = rendered.split(marker)
        return self.ids(before), self.ids(after)

    def loss(self, examples, module, donor, anchored, audit):
        m = self.model.model
        visual_masks = []
        xs = []
        labels = []
        starts = []
        foil = []
        anchors = []
        device = self.embed.weight.device
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for q, h, answer, other in examples:
                if h not in self.verified:
                    if image_content_hash(DATA / (h + ".jpg")) != h:
                        raise ValueError("Training input RGB changed")
                    self.verified.add(h)
                f = feature(h).cuda().float()
                vision = module(f)
                if anchored:
                    with torch.no_grad():
                        original = donor(f).float()
                    anchors.append(
                        (vision.float() - original).square().mean()
                        / original.square().mean().clamp_min(1e-7)
                    )
                left, right = self.parts(q)
                target = self.ids(answer) + [self.end]
                foil_ids = self.ids(other) if other is not None else []
                if foil_ids and (
                    foil_ids[:-1] != target[:-2] or foil_ids[-1] == target[-2]
                ):
                    raise ValueError("Foil not aligned to native answer letter")
                before = self.embed(torch.tensor(left, device=device))
                after = self.embed(torch.tensor(right + target[:-1], device=device))
                own = len(before) + len(vision) + len(right)
                x = torch.cat((before, vision, after))
                if audit:
                    reference = prepare_interleaved(
                        m,
                        [
                            dict(type="image", value=str(DATA / (h + ".jpg"))),
                            dict(type="text", value=q),
                        ],
                        len(target),
                    )
                    if not torch.equal(x[:own].detach(), reference["inputs_embeds"][0]):
                        raise ValueError(
                            "Differentiable input differs from native prefill"
                        )
                mask = torch.zeros(len(x), dtype=torch.bool, device=device)
                mask[len(before) : len(before) + len(vision)] = True
                xs.append(x)
                visual_masks.append(mask)
                starts.append(own - 1)
                labels.append(target)
                foil.append(foil_ids[-1] if foil_ids else None)
            x = nn.utils.rnn.pad_sequence(xs, batch_first=True)
            valid = (
                torch.arange(x.size(1), device=device)[None, :]
                < torch.tensor([len(v) for v in xs], device=device)[:, None]
            )
            masks = nn.utils.rnn.pad_sequence(visual_masks, batch_first=True)
            set_modality_mask(m.base, masks, valid)
            hidden = m.base.model(
                inputs_embeds=x, attention_mask=valid, use_cache=False
            ).last_hidden_state
            terms = []
            for j, (start, target, wrong) in enumerate(
                zip(starts, labels, foil, strict=True)
            ):
                logits = m.base.lm_head(hidden[j, start : start + len(target)]).float()
                ids = torch.tensor(target, device=device)
                ce = F.cross_entropy(logits, ids, reduction="none")
                if wrong is not None:
                    letter = len(target) - 2
                    term = (
                        ce[letter]
                        + 0.1 * ce[:letter].mean()
                        + 0.1 * ce[-1]
                        + 0.35
                        * F.softplus(
                            1 - logits[letter, target[letter]] + logits[letter, wrong]
                        )
                    )
                else:
                    term = ce[:-1].mean() + 0.1 * ce[-1]
                terms.append(term)
        primary = torch.stack(terms).mean()
        anchor = torch.stack(anchors).mean() if anchors else primary.new_zeros(())
        return primary + anchor, primary.detach(), anchor.detach()


def update_status(phase, **extra):
    from scripts.report_r3_long_trial import progress

    doc = dict(phase=phase, utc=time.time(), **extra)
    atomic(OUT / "status.json", doc)
    progress()


def rank(value, parent):
    passing = int(
        value["correct"] > parent["correct"] and value["gain"] > parent["gain"]
    )
    return (passing, value["correct"] + value["gain"], value["correct"], value["gain"])


def main():
    from scripts.prepare_image_grounding_v1 import freeze

    prepare_data()
    freeze(
        OUT / "training_recipe.json",
        dict(
            block_steps=BLOCK,
            examples_per_step=4,
            format="Answer: <letter> + Giga EOS 128001",
            mc="CE(letter) + 0.1 CE(prefix) + 0.1 CE(EOS) + 0.35 softplus(1 - correct_logit + opposite_image_letter_logit)",
            open="mean CE(answer) + 0.1 CE(EOS)",
            anchor="1.0 normalized MSE of continuous tokens relative to frozen donor",
            data="one ordinary GQA pair each step; second slot alternates GQA and scene/spatial/relations, 2 open QA on every fifth step",
            step_seed="42000000 + step",
            optimizer="AdamW, weight decay 0.01, global norm clip 1",
            selection="strict improvement on both correct and correct-shuffled against transfer, then highest correct+gain, then correct, earliest step",
            monitor="64 dev pairs, full unrestricted greedy answers every 128 steps per arm; independent 160 test pairs and two complete public benchmarks only after selection",
        ),
    )
    if (OUT / "selection.json").is_file():
        return
    # VLMEvalKit disables autograd during import. Preserve the training context.
    with torch.enable_grad():
        check_harness()
    protocol = read(OUT / "protocol.json")
    budget = read(OUT / "budget.json")
    model, _ = restore_short("transfer")
    donor = model.model.projector
    inputs = Prefill(model)
    data = TrainData()
    dev = gqa_inputs("dev")
    baseline = eval_set(
        model, "transfer", DONOR_SHA, "GQA_dev", dev, OUT / "dev" / "transfer"
    )
    modules = {a: create_arm(a, donor) for a in ARMS}
    state = {}
    for arm, (module, named) in modules.items():
        folder = RUN / arm
        folder.mkdir(exist_ok=True, parents=True)
        ensure_disk_space(folder, 2**30, 32 * 2**30)
        opt = torch.optim.AdamW(
            named.values(), lr=protocol["lr"][arm], weight_decay=0.01
        )
        s = dict(step=0, best=None, opt=opt, seen_dev=0)
        if (folder / "last.pt").is_file():
            ck = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
            if ck["identity"] != identity(arm):
                raise ValueError("Resume identity mismatch")
            load_delta(named, ck["delta"])
            opt.load_state_dict(ck["optimizer"])
            s.update({k: ck[k] for k in ("step", "best", "seen_dev")})
            del ck
        state[arm] = s

    def persist(arm):
        ensure_disk_space(RUN / arm, 256 * 2**20, 32 * 2**30)
        module, named = modules[arm]
        s = state[arm]
        save(
            RUN / arm / "last.pt",
            dict(
                identity=identity(arm),
                delta=deltas(named),
                optimizer=s["opt"].state_dict(),
                **{k: s[k] for k in ("step", "best", "seen_dev")},
            ),
        )

    first_round = min(v["seen_dev"] for v in state.values()) // BLOCK + 1
    duration = 0.0
    round_id = first_round
    while (
        round_id == 1
        or time.time() + max(duration * 1.1, 300) < budget["train_end"]
        or any(s["step"] >= (round_id - 1) * BLOCK + 1 for s in state.values())
    ):
        begin = time.time()
        for arm in ARMS:
            s = state[arm]
            module, named = modules[arm]
            model.model.projector = module
            if s["seen_dev"] >= round_id * BLOCK:
                continue
            allowed = {id(p) for p in named.values()}
            if {id(p) for p in model.model.parameters() if p.requires_grad} != allowed:
                raise RuntimeError("Updating parameters outside active bridge")
            while s["step"] < round_id * BLOCK:
                step = s["step"] + 1
                batch = data.examples(step)
                s["opt"].zero_grad(set_to_none=True)
                with torch.enable_grad():
                    loss, primary, anchor = inputs.loss(
                        batch, module, donor, arm == "anchored", step == 1
                    )
                    loss.backward()
                norm = nn.utils.clip_grad_norm_(
                    named.values(), 1, error_if_nonfinite=True
                )
                if any(p.grad is None for p in named.values()) or not float(norm):
                    raise RuntimeError("Missing gradient")
                s["opt"].step()
                s["step"] = step
                if step == 1 or step % 16 == 0:
                    torch.cuda.synchronize()
                    update_status(
                        "обучение",
                        arm=arm,
                        step=step,
                        round=round_id,
                        loss=float(primary),
                        anchor=float(anchor),
                        grad_norm=float(norm),
                        steps={k: v["step"] for k, v in state.items()},
                        trainable=sum(p.numel() for p in named.values()),
                    )
                    print(
                        "update",
                        arm,
                        step,
                        float(primary),
                        float(anchor),
                        float(norm),
                        flush=True,
                    )
                if step % 32 == 0:
                    persist(arm)
            step = s["step"]
            # Candidate identity binds every prediction to the exact tensor values.
            h = hashlib.sha256()
            for k, v in named.items():
                h.update(k.encode())
                h.update(v.detach().cpu().contiguous().numpy().tobytes())
            receipt = h.hexdigest()
            update_status("валидация", arm=arm, step=step, round=round_id)
            dev_score = eval_set(
                model,
                arm,
                receipt,
                "GQA_dev",
                dev,
                OUT / "dev" / arm / f"step_{step:06d}",
            )
            if s["best"] is None or rank(dev_score, baseline) > rank(
                s["best"], baseline
            ):
                best = RUN / arm / "best.pt"
                save(best, dict(identity=identity(arm), delta=deltas(named), step=step))
                s["best"] = dict(**dev_score, step=step, sha256=sha(best))
            s["seen_dev"] = step
            persist(arm)
        duration = time.time() - begin
        atomic(
            OUT / "round.json",
            dict(
                round=round_id,
                step=round_id * BLOCK,
                seconds=duration,
                arms={k: s["best"] for k, s in state.items()},
            ),
        )
        round_id += 1
    ranking = sorted(ARMS, key=lambda a: rank(state[a]["best"], baseline), reverse=True)
    challenger = ranking[0]
    deployment = (
        challenger if rank(state[challenger]["best"], baseline)[0] else "transfer"
    )
    result = dict(
        deployment=deployment,
        ranking=ranking,
        arms={k: s["best"] for k, s in state.items()},
        baseline=baseline,
        rounds=round_id - 1,
        steps_per_arm=state[challenger]["seen_dev"],
        selected_before_test=time.time(),
    )
    atomic(OUT / "selection.json", result)
    # Publish evaluated finalists, never optimizer checkpoints.
    publish = {
        str((RUN / a / "best.pt").relative_to(ROOT)): dict(
            sha256=state[a]["best"]["sha256"],
            bytes=(RUN / a / "best.pt").stat().st_size,
        )
        for a in ranking[:2]
    }
    atomic(OUT / "weights.json", publish)
    update_status("веса зафиксированы", deployment=deployment, ranking=ranking)
