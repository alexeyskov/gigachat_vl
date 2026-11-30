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
    p.add_argument("--method", choices=["R2", "R5", "R6"], required=True)
    p.add_argument(
        "--continuous", action="store_true", help="Use the direct image-only visual prefix"
    )
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument(
        "--record",
        type=Path,
        help="Save the answer, input modalities and checkpoint identity as JSON",
    )
    args = p.parse_args()
    if not 1 <= args.max_new_tokens <= 256:
        p.error("max-new-tokens must be in 1..256")
    path = args.image.resolve(strict=True)
    if args.continuous:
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
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_hit = (CACHE / (h + ".pt")).is_file()
    if not cache_hit:
        ensure_disk_space(CACHE, 1024**2, 32 * 1024**3)
        item = model.model.extractor.encode_paths([str(path)])[0]
        save(h, item)
    answer, ids = generate(model, [(args.question, h, "")], args.max_new_tokens)[0]
    if args.record:
        atomic(
            args.record,
            dict(
                method=args.method,
                continuous=args.continuous,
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
