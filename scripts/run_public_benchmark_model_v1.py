#!/usr/bin/env python3
"""Evaluate one final R1–R6 model on complete public datasets, resumably."""
from __future__ import annotations
import argparse,hashlib,importlib.metadata,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.eval.vlm_benchmark_runtime_v1 import atomic,catalog,choose,run_one,sha
from scripts.prepare_public_benchmarks_v1 import DATA,DATASETS,RESULTS,setup_data


def native_replay(adapter,run,output):
    expected=json.loads((run/'evaluation/after_internal116.predictions.jsonl').open().readline())
    source=ROOT/'datasets/research/budget18-en-v1/internal_selection_116.jsonl'
    records=[json.loads(line) for line in source.read_text().splitlines()]
    record=next(r for r in records if r['record_id']==expected['record_id'])
    public={k:record[k] for k in ('record_id','question','image_paths','image_hashes')}
    actual=adapter.native_inference.generate_prediction(adapter.model,public,max_new_tokens=64)
    if (actual['prediction']!=expected['prediction'] or
            actual['generated_token_ids']!=expected['generation']['generated_token_ids'] or
            actual['prompt_sha256']!=expected['generation']['prompt_sha256']):
        raise ValueError('Frozen final weights failed exact native answer replay before public evaluation')
    receipt=dict(status='passed',native_records_replayed=1,checkpoint_sha256=adapter.loading['checkpoint_sha256'],
        learned_tensors_exactly_restored=adapter.loading['learned_tensors_exactly_restored'],record_id=record['record_id'])
    atomic(output/'native_loading_and_replay.json',receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--probe-only',action='store_true')
    parser.add_argument('--datasets',nargs='+',default=list(DATASETS))
    args=parser.parse_args()
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    from src.eval.research_final_benchmark_v1 import FinalCheckpointVLM,BufferedBenchmarkAdapter
    run=args.run.resolve(strict=True);output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    print(json.dumps(dict(event='loading_final_model',run=str(run))),flush=True)
    started=time.time()
    adapter=FinalCheckpointVLM(run,max_new_tokens=64,max_context=4096)
    atomic(output/'model_loading.json',adapter.loading)
    native_replay(adapter,run,output)
    print(json.dumps(dict(event='native_final_model_replay_passed',elapsed_seconds=time.time()-started)),flush=True)
    if args.probe_only:return
    builder,budget=setup_data()
    manifests=[ROOT/'datasets/research/budget18-en-v1'/name for name in
        ('alignment_train.jsonl','alignment_a1_train.jsonl','sft_multimodal_train.jsonl')]
    manifests.append(ROOT/'datasets/research/detection-v1/detection_train.jsonl')
    reference={str(p.relative_to(ROOT)):sha(p) for p in manifests}
    training_hashes={h for p in manifests for line in p.read_text().splitlines()
                     for h in json.loads(line).get('image_hashes',[])}
    batch_size=8
    packages={name:importlib.metadata.version(name) for name in ('torch','transformers','peft','bitsandbytes','pandas','numpy')}
    protocol=dict(schema_version=1,model_source=dict(kind='research',run=str(run),checkpoint='best',
        checkpoint_sha256=adapter.loading['checkpoint_sha256'],config_sha256=sha(run/'resolved_config.json')),
        campaign='public_benchmarks_v1',harness=catalog()['harness'],seed=42,
        generation=dict(max_new_tokens=64,do_sample=False,num_beams=1,max_context=4096,
            batch_size=batch_size,padding='none; stable groups with identical exact prefill length'),
        quantization='FP32 masters/BF16 compute' if adapter.model.args.recipe=='4f' else 'NF4 double quant, BF16 compute, FP32 LoRA',
        visual_tokens_per_image=729,local_training_image_reference=reference,packages=packages,
        source_sha256={name:sha(ROOT/name) for name in ('scripts/run_public_benchmark_model_v1.py',
            'src/eval/research_final_benchmark_v1.py','src/eval/research_benchmark_model_v1.py',
            'src/eval/vlm_benchmark_runtime_v1.py')},
        external_judge=False,training_checkpoint_selection=False)
    for entry in choose(names=args.datasets):
        while True:
            release=RESULTS/'data_release.json'
            if release.exists() and entry['name'] in json.loads(release.read_text()).get('datasets',{}):break
            print(json.dumps(dict(event='waiting_for_dataset',dataset=entry['name'])),flush=True)
            time.sleep(10)
        dataset=builder(entry['name'])
        if len(dataset.data)!=DATASETS[entry['name']]:raise ValueError('Complete benchmark row count differs')
        target=output/entry['name']
        print(json.dumps(dict(event='prepare_exact_length_groups',dataset=entry['name'])),flush=True)
        buffered=BufferedBenchmarkAdapter(adapter,dataset,batch_size=batch_size,budget=budget)
        atomic(target/'inference_grouping.json',{**buffered.plan,'groups':buffered.groups})
        journal=target/'predictions.jsonl'
        if journal.exists():buffered.seek(sum(1 for line in journal.open() if line.strip()))
        result=run_one(dataset,entry,buffered,target,dict(protocol,inference_grouping=buffered.plan),limit=None,seed=42,
            budget=budget,training_hashes=training_hashes,judge_workers=2)
        print(json.dumps(dict(event='public_dataset_completed',**result)),flush=True)
        del dataset,buffered
    atomic(output/'completed.json',dict(status='completed',datasets=args.datasets,elapsed_seconds=time.time()-started))


if __name__=='__main__':main()
