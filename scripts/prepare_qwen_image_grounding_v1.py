#!/usr/bin/env python3
"""Restore a pinned, separately owned native Qwen source for a paired control."""
from __future__ import annotations
import concurrent.futures, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_image_grounding_v1 import atomic, read, sha
from src.utils.research_storage import DiskBudget
BASE = ROOT / 'research_results/qwen_image_grounding_v1'
SOURCE = ROOT / 'cache/baselines/qwen25_image_grounding_v1/source'
OLD = ROOT / 'research_results/qwen25_native_int4_internal116_v1'
REPO = 'Qwen/Qwen2.5-VL-7B-Instruct'
REV = 'cc594898137f460bfe9f0759e9844b3ce807cfb5'

def main():
    from huggingface_hub import hf_hub_download
    manifest = read(OLD / 'source_content_hashes.json')
    assert (manifest['repo'], manifest['revision']) == (REPO, REV)
    BASE.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    owner = dict(owner='qwen_image_grounding_v1', repo=REPO, revision=REV)
    marker = SOURCE / '.owner.json'
    if marker.exists() and read(marker) != owner:
        raise ValueError('Foreign source directory')
    atomic(marker, owner)
    required = sum(x['bytes'] for x in manifest['files']
                   if not (SOURCE / Path(x['path']).name).is_file() and not Path(x['path']).is_file())
    budget = DiskBudget(ROOT, 32)
    before = budget.ensure_space(required + 256 * 2**20)
    atomic(BASE / 'download_intent.json', dict(**owner, missing_bytes=required,
           disk_before=before, original_source_manifest_sha256=sha(OLD/'source_content_hashes.json')))

    def obtain(entry):
        name = Path(entry['path']).name
        target = SOURCE / name
        borrowed = False
        if not target.is_file():
            original = Path(entry['path'])
            if original.is_file():
                if os.path.lexists(target):
                    raise ValueError('Broken/foreign source pointer: ' + name)
                target.symlink_to(original.resolve())
                borrowed = True
            else:
                target = Path(hf_hub_download(REPO, name, revision=REV, local_dir=SOURCE))
        if target.stat().st_size != entry['bytes'] or sha(target) != entry['sha256']:
            raise ValueError('Pinned native source bytes differ: ' + name)
        result = dict(name=name, path=str(target), bytes=entry['bytes'], sha256=entry['sha256'],
                      borrowed_shared_metadata=borrowed or target.is_symlink())
        print(json.dumps(dict(event='native_source_verified', **result)), flush=True)
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        files = list(pool.map(obtain, manifest['files']))
    atomic(BASE/'source_manifest.json', dict(repo=REPO, revision=REV, files=files,
           original_manifest_sha256=sha(OLD/'source_content_hashes.json')))
    atomic(BASE/'source_ready.json', dict(status='ready', source=str(SOURCE), repo=REPO,
           revision=REV, files=len(files), source_manifest_sha256=sha(BASE/'source_manifest.json'),
           disk_after=budget.report(), finished_unix=time.time()))
    print(json.dumps(dict(event='qwen_grounding_source_ready', files=len(files))), flush=True)

if __name__ == '__main__':
    main()
