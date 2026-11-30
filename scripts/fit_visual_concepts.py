"""Fit an image-only visual vocabulary, with local supervision from the GQA train scene graphs."""

import collections
import json
import math
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from scripts.train_grounded_continuation import RUN, BASE, read, sha, atomic, feature, save
from scripts.prepare_grounded_continuation import GQA, GQA_INSTRUCTIONS

# These terms can be valid answers but carry little identifying information in a scene inventory.
GENERIC = {
    "object",
    "person",
    "people",
    "something",
    "thing",
    "picture",
    "area",
    "place",
    "scene",
    "side",
    "part",
    "he",
    "she",
    "it",
    "they",
}


class ConceptHead(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3584, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(512, count),
        )
        self.register_buffer("mean", torch.zeros(3584))
        self.register_buffer("std", torch.ones(3584))

    def forward(self, features):
        x = ((features.float() - self.mean) / self.std).clamp(-6, 6)
        spatial = self.mlp(x)
        global_score = torch.logsumexp(spatial, dim=1) - math.log(spatial.shape[1])
        return global_score, spatial


def scene_data(data):
    graph_zip = GQA / "scene_graphs/sceneGraphs.zip"
    with zipfile.ZipFile(graph_zip) as f:
        graphs = json.loads(f.read("train_sceneGraphs.json"))
    ids = {r["id"]: r["image"] for r in read(BASE / "train_qa.json")}
    for p in read(BASE / "dev.json"):
        ids.update(zip(p["ids"], p["images"]))
    mapping = {}
    source = GQA_INSTRUCTIONS
    for b in pq.ParquetFile(source).iter_batches(columns=["id", "imageId"]):
        for r in b.to_pylist():
            if r["id"] in ids:
                mapping[ids[r["id"]]] = r["imageId"]
    true = {}
    for h, image_id in mapping.items():
        g = graphs[image_id]
        boxes = []
        for obj in g["objects"].values():
            x, y, w, hgt = (obj[k] for k in ("x", "y", "w", "h"))
            tags = [obj["name"]] + [a + " " + obj["name"] for a in obj["attributes"]]
            boxes.append(
                (
                    tags,
                    [
                        x / g["width"],
                        y / g["height"],
                        (x + w) / g["width"],
                        (y + hgt) / g["height"],
                    ],
                )
            )
        true[h] = (boxes, [g[k] for k in ("location", "weather") if g.get(k)])
    return true, sha(graph_zip)


def targets(data, true):
    train = data["train"] + data["captions"]
    ids = train + data["dev"]
    labels = {h: set(data["labels"][h]) for h in ids}
    for h, (boxes, scene) in true.items():
        labels[h].update(scene)
        for tags, _ in boxes:
            labels[h].update(tags)
    counts = collections.Counter(w for h in train for w in labels[h])
    vocab = sorted(w for w, n in counts.items() if n >= 10 and w not in GENERIC)
    index = {w: i for i, w in enumerate(vocab)}
    y = torch.zeros(len(ids), len(vocab))
    sp = torch.zeros(len(ids), 16, len(vocab), dtype=torch.bool)
    for i, h in enumerate(ids):
        y[i, [index[w] for w in labels[h] if w in index]] = 1
        if h not in true:
            continue
        for tags, (x1, y1, x2, y2) in true[h][0]:
            indices = [index[t] for t in tags if t in index]
            # At least the center cell also for small objects.
            cells = {(min(3, max(0, int(2 * (y1 + y2)))) * 4 + min(3, max(0, int(2 * (x1 + x2)))))}
            for k in range(16):
                if x1 <= (k % 4 + 0.5) / 4 <= x2 and y1 <= (k // 4 + 0.5) / 4 <= y2:
                    cells.add(k)
            for cell in cells:
                sp[i, cell, indices] = True
    return ids, vocab, y, sp, torch.tensor([h in true for h in ids]), len(train)


def main():
    torch.set_num_threads(3)
    torch.manual_seed(42)
    data = read(BASE / "concept_data.json")
    true, graph_sha = scene_data(data)
    ids, vocab, y, local, annotated, n = targets(data, true)
    # All normalization statistics and positive class weights use training IDs only.
    features = torch.stack([feature(h) for h in ids]).cuda()
    y, local, annotated = y.cuda(), local.cuda(), annotated.cuda()
    head = ConceptHead(len(vocab)).cuda()
    xx = features[:n].float()
    head.mean.copy_(xx.mean((0, 1)))
    head.std.copy_(xx.std((0, 1)).clamp_min(0.025))
    del xx
    count = y[:n].sum(0)
    weight = ((n - count) / (count + 1)).sqrt().clamp(1, 12)
    local_weight = (
        ((16 * annotated[:n].sum() - local[:n].sum((0, 1))) / (1 + local[:n].sum((0, 1))))
        .sqrt()
        .clamp(1, 18)
    )
    opt = torch.optim.AdamW(head.parameters(), lr=0.001)
    best = -1
    report = []
    (RUN / "concepts").mkdir(parents=True, exist_ok=True)
    for epoch in range(1, 25):
        head.train()
        opt.param_groups[0]["lr"] = (
            0.00015 + 0.00085 * (1 + math.cos(math.pi * (epoch - 1) / 24)) / 2
        )
        for idx in torch.randperm(n, device="cuda").split(96):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                score, sp = head(features[idx])
            global_loss = F.binary_cross_entropy_with_logits(
                score.float(), y[idx], pos_weight=weight
            )
            mask = annotated[idx]
            dense_loss = (
                F.binary_cross_entropy_with_logits(
                    sp[mask].float(), local[idx][mask].float(), pos_weight=local_weight
                )
                if mask.any()
                else 0
            )
            loss = global_loss + 0.45 * dense_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            score, _ = head(features[n:])
        precision = y[n:].gather(1, score.topk(8).indices).mean().item()
        report.append(dict(epoch=epoch, dev_precision_at_8=precision))
        if precision > best:
            best = precision
            save(
                RUN / "concepts/best.pt",
                dict(
                    head=head.state_dict(), vocab=vocab, prevalence=(count / n).cpu(), epoch=epoch
                ),
            )
        print(epoch, precision, flush=True)
    top = count.topk(8).indices
    atomic(
        BASE / "semantic_training.json",
        dict(
            epochs=report,
            train_images=n,
            dev_images=len(ids) - n,
            classes=len(vocab),
            dev_constant_precision_at_8=float(y[n:, top].mean()),
            graph_sha256=graph_sha,
            head_sha256=sha(RUN / "concepts/best.pt"),
            inputs_sha256=sha(BASE / "concept_data.json"),
        ),
    )


if __name__ == "__main__":
    main()
