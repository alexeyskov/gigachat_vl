"""Answer a new single-image question with a selected Giga grounding continuation."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_semantic_continuation import SemanticModel, restore, RUN
from scripts.cache_grounded_continuation import CACHE, save
from scripts.eval_grounded_continuation import generate
from scripts.prepare_grounded_continuation import BASE
from scripts.prepare_image_grounding_v1 import atomic, read, sha
from src.dataset.vision_cache import image_content_hash, ensure_disk_space


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--question", required=True)
    p.add_argument("--method", choices=["R2", "R3", "R5", "R6"], required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--continuous", action="store_true", help="Use the direct image-only visual prefix"
    )
    modes.add_argument("--spatial", action="store_true", help="Use the selected 8x8 spatial continuation")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument(
        "--record",
        type=Path,
        help="Save the answer, input modalities and checkpoint identity as JSON",
    )
    p.add_argument("--routing-revision", choices=["selected", "parent", "candidate", "control", "content"],
                   help="Select a Giga R3 or spatial R5 routing revision")
    modes.add_argument("--bridge-revision", choices=["native", "transfer", "trained", "long-selected", "long-finalist", "long-runner-up"],
                       help="Use the native R3 visual input or its frozen/trained R5 vision bridge")
    args = p.parse_args()
    if args.bridge_revision and (args.method != "R3" or args.routing_revision):
        p.error("bridge-revision requires the native R3 backbone")
    if args.routing_revision and not (args.method == "R3" or args.method == "R5" and args.spatial):
        p.error("routing-revision applies to R3 or R5 --spatial")
    if args.routing_revision == "content" and args.method != "R5":
        p.error("content calibration is available only for R5")
    if args.method == "R3" and (args.continuous or args.spatial):
        p.error("R3 uses the full native donor sequence")
    if not 1 <= args.max_new_tokens <= 256:
        p.error("max-new-tokens must be in 1..256")
    path = args.image.resolve(strict=True)
    if args.method == "R3":
        from scripts.train_route_refinement import restore_routing
        if args.bridge_revision and args.bridge_revision.startswith("long-"):
            from scripts.train_r3_long_trial import selected_model
            revision = args.bridge_revision.removeprefix("long-").replace("-", "_")
            model, selected = selected_model(revision)
        elif args.bridge_revision:
            from scripts.r3_bridge_trial import restore as restore_bridge
            model, selected = restore_bridge(args.bridge_revision)
        else:
            model, selected = restore_routing("R3", args.routing_revision or "selected")
        model.parent.max_new_tokens = args.max_new_tokens
        msg = [dict(type="image", value=str(path)), dict(type="text", value=args.question)]
        answer = model.parent.generate_many([msg])[0]
        if args.record:
            atomic(args.record, dict(**answer, method="R3", question=args.question,
                                     bridge_revision=args.bridge_revision, selected_sha256=selected, parent_sha256=model.binding,
                                     RGB_sha256=image_content_hash(path)))
        print(answer["prediction"])
        return
    cache = CACHE
    if args.spatial:
        from scripts.cache_spatial_grounding import CACHE as cache, pack
        from scripts.train_grounded_continuation import save as save_tensor
        from scripts.train_spatial_grounding import restore_spatial

        if args.method == "R5":
            from scripts.train_route_refinement import restore_routing
            model, selected = restore_routing("R5", args.routing_revision or "selected")
        else:
            model, selected = restore_spatial(args.method)
    elif args.continuous:
        from scripts.train_direct_grounding import restore_direct
        from scripts.prepare_direct_grounding import OUT

        model = restore_direct(args.method)
        selected = read(OUT / args.method / "selection.json")["sha256"]
    else:
        checkpoint = RUN / args.method / "selected.pt"
        if read(BASE / args.method / "selection.json")["sha256"] != sha(checkpoint):
            raise ValueError("Selected continuation weights differ from their validation receipt")
        model = SemanticModel(args.method)
        restore(model, checkpoint)
        selected = read(BASE / args.method / "selection.json")["sha256"]
    h = image_content_hash(path)
    cache.mkdir(parents=True, exist_ok=True)
    cache_hit = (cache / (h + ".pt")).is_file()
    if not cache_hit:
        ensure_disk_space(cache, 1024**2, 32 * 1024**3)
        item = model.model.extractor.encode_paths([str(path)])[0]
        if args.spatial:
            save_tensor(cache / (h + ".pt"), pack(item))
        else:
            save(h, item)
    answer, ids = generate(model, [(args.question, h, "")], args.max_new_tokens)[0]
    if args.record:
        atomic(
            args.record,
            dict(
                method=args.method,
                continuous=args.continuous or args.spatial,
                spatial=args.spatial,
                selected_sha256=selected,
                parent_sha256=model.binding,
                RGB_sha256=h,
                pooled_cache_hit=cache_hit,
                question=args.question,
                answer=answer,
                generated_ids=ids,
                max_new_tokens=args.max_new_tokens,
                **model.last_prefill[0],
            ),
        )
    print(answer)


if __name__ == "__main__":
    main()
