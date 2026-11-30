#!/usr/bin/env python3
"""Freeze RGB-distinct paired image interventions; no training or GPU work."""
from __future__ import annotations
import hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
BASE=ROOT/'research_results/image_grounding_v1'
METHODS=('R5','R6','R2')
DATASETS=('RealWorldQA','MMStar','detection_test64')
SEED=42

def read(path):return json.loads(Path(path).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*2**20),b''):h.update(chunk)
    return h.hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(path)
def freeze(path,value):
    if Path(path).exists() and read(path)!=value:raise ValueError('Frozen artifact changed: '+str(path))
    atomic(path,value)
def rows(path):return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def derangement(records,seed=SEED):
    """Global token/geometry match without consulting questions or answers."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    tokens=np.array([r['image']['visual_tokens'] for r in records])
    sizes=np.array([r['image']['size'] for r in records],float)
    area=np.log(sizes.prod(1));aspect=np.log(sizes[:,0]/sizes[:,1])
    cost=np.abs(tokens[:,None]-tokens[None,:])*1000.
    cost+=np.abs(aspect[:,None]-aspect[None,:])*10+np.abs(area[:,None]-area[None,:])
    cost+=np.random.default_rng(seed).uniform(0,1e-4,cost.shape)
    hashes=np.array([r['image']['rgb_sha256'] for r in records])
    forbidden=hashes[:,None]==hashes[None,:];cost[forbidden]=1e15
    source,target=linear_sum_assignment(cost)
    assert source.tolist()==list(range(len(records)))
    if forbidden[source,target].any():raise ValueError('No RGB-distinct permutation exists')
    assert sorted(target.tolist())==list(range(len(records)))
    return target.tolist()

def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    torch.set_num_threads(4)
    from PIL import Image,ImageOps
    from src.dataset.vision_cache import image_content_hash,VisionFeatureCache
    from scripts.prepare_public_benchmarks_v1 import setup_data
    public_plan=read(ROOT/'configs/eval/public_benchmark_plan_v1.json')
    for name,value in public_plan['source_sha256'].items():
        if sha(ROOT/name)!=value:raise ValueError('Frozen public source changed: '+name)
    jobs=[]
    manifest=read(ROOT/'exports/paper_v2/all-final/manifest.json')
    unavailable=[]
    for method in METHODS:
        job=next(j for j in public_plan['jobs'] if j['id']==f'giga31__qwen25__{method}')
        run=ROOT/job['run'];path=run/'best/state.pt'
        exported=next(r for r in manifest['selected_weights'] if r['id'].startswith(f'giga31__qwen25__{method}__'))
        proof=read(run/'native_reload_proof.json');loading=read(Path(job['output'])/'model_loading.json')
        if not path.exists():
            alternatives=[ROOT/'exports/paper_v2/all-final'/exported['checkpoint'],Path(loading['checkpoint'])]
            unavailable.append(dict(method=method,missing=str(path),alternatives=[str(p) for p in alternatives],available=[p.exists() for p in alternatives]))
            continue
        if proof['checkpoint_sha256']!=job['checkpoint_sha256'] or exported['checkpoint_sha256']!=job['checkpoint_sha256']:
            raise ValueError('Checkpoint manifest/proof disagreement')
        jobs.append(dict(**job,checkpoint=str(path.resolve()),checkpoint_bytes=path.stat().st_size,
            config_sha256=sha(run/'resolved_config.json'),public_loading=loading))
    if not jobs:raise ValueError('No final models available')
    fingerprints={j['public_loading']['cache_fingerprint'] for j in jobs}
    if len(fingerprints)!=1:raise ValueError('Vision fingerprints differ')
    cache=VisionFeatureCache(ROOT/'cache/vision/derived_vision_v1',fingerprints.pop(),reserve_bytes=32*2**30)
    image_metadata={}
    def image(path):
        path=str(Path(path).resolve(strict=True))
        if path not in image_metadata:
            rgb=image_content_hash(path)
            feature_path=cache.path_for_hash(rgb)
            payload=torch.load(feature_path,map_location='cpu',weights_only=True,mmap=True)
            assert payload['image_hash']==rgb and payload['fingerprint']==cache.fingerprint
            with Image.open(path) as im:size=list(ImageOps.exif_transpose(im).size)
            image_metadata[path]=dict(path=path,rgb_sha256=rgb,size=size,
                visual_tokens=int(payload['valid_token_count']),cache_path=str(feature_path),
                feature_checksum=payload['checksum'])
        return image_metadata[path]
    builder,budget=setup_data();summaries={};artifacts={}
    for name in DATASETS:
        records=[]
        if name=='detection_test64':
            path=ROOT/'datasets/research/detection-v1/detection_test.jsonl'
            for ordinal,r in enumerate(rows(path)):
                assert len(r['image_paths'])==1
                records.append(dict(ordinal=ordinal,index=r['record_id'],question=r['question'],
                    message=[dict(type='image',value=r['image_paths'][0]),dict(type='text',value=r['question'])],
                    image=image(r['image_paths'][0]),source_image_id=str(r['source']['image_id']),
                    text_sha256=hashlib.sha256(r['question'].encode()).hexdigest(),record=r))
            source_sha=sha(path)
        else:
            dataset=builder(name)
            for ordinal in range(len(dataset.data)):
                row=dataset.data.iloc[ordinal];message=dataset.build_prompt(row)
                paths=[m['value'] for m in message if m['type']=='image']
                assert len(paths)==1
                text=''.join(m['value'] for m in message if m['type']=='text')
                options={ch:str(row[ch]) for ch in 'ABCD' if ch in row and isinstance(row[ch],str)}
                records.append(dict(ordinal=ordinal,index=str(row['index']),question=str(row['question']),
                    message=message,image=image(paths[0]),source_image_id=str(row['index']),options=options,
                    answer=str(row['answer']),text_sha256=hashlib.sha256(text.encode()).hexdigest()))
            source_sha=sha(dataset.data_path)
            for job in jobs:
                old=Path(job['output'])/name
                protocol=read(old/'protocol.json');summary=read(old/'summary.json');answers=rows(old/'predictions.jsonl')
                assert len(answers)==len(records)==summary['records']
                assert summary['predictions_sha256']==sha(old/'predictions.jsonl')
                assert protocol['model_source']['checkpoint_sha256']==job['checkpoint_sha256']
                assert protocol['dataset_source_sha256']==source_sha
                assert protocol['selected_indices']==[r['index'] for r in records]
                assert protocol['generation']['max_new_tokens']==64 and not protocol['generation']['do_sample']
                assert protocol['source_sha256']==public_plan['source_sha256']
                for r,a in zip(records,answers,strict=True):assert r['ordinal']==a['ordinal'] and r['index']==a['index']
                # Question, options and gold labels are checked against the old scorer table.
                import pandas as pd
                table=pd.read_excel(old/'predictions.xlsx',dtype={'index':str})
                for r,(_,v) in zip(records,table.iterrows(),strict=True):
                    assert str(v['index'])==r['index'] and str(v['question'])==r['question'] and str(v['answer'])==r['answer']
                    assert all(str(v[k])==value for k,value in r['options'].items())
        permutation=derangement(records)
        mapping=[]
        for r,j in zip(records,permutation,strict=True):
            t=records[j]
            mapping.append(dict(ordinal=r['ordinal'],index=r['index'],source_image_id=r['source_image_id'],
                target_ordinal=j,target_index=t['index'],target_image_id=t['source_image_id'],
                source_rgb_sha256=r['image']['rgb_sha256'],target_rgb_sha256=t['image']['rgb_sha256'],
                source_size=r['image']['size'],target_size=t['image']['size'],
                source_visual_tokens=r['image']['visual_tokens'],target_visual_tokens=t['image']['visual_tokens'],
                visual_token_difference=t['image']['visual_tokens']-r['image']['visual_tokens']))
        record_path=BASE/'data'/f'{name}.json';map_path=BASE/'permutations'/f'{name}.json'
        freeze(record_path,dict(dataset=name,source_sha256=source_sha,records=records))
        freeze(map_path,dict(seed=SEED,strategy='linear_sum_assignment: token difference*1000 + log aspect difference*10 + log area difference + seeded tie-break; identical RGB forbidden',rows=mapping))
        artifacts[name]=dict(records=str(record_path.relative_to(BASE)),records_sha256=sha(record_path),
            permutation=str(map_path.relative_to(BASE)),permutation_sha256=sha(map_path),source_sha256=source_sha,count=len(records))
        summaries[name]=dict(records=len(records),unique_RGB_images=len({r['image']['rgb_sha256'] for r in records}),
            same_RGB_substitutions=sum(r['source_rgb_sha256']==r['target_rgb_sha256'] for r in mapping),
            equal_visual_token_counts=sum(r['visual_token_difference']==0 for r in mapping),
            mean_abs_visual_token_difference=sum(abs(r['visual_token_difference']) for r in mapping)/len(mapping),
            constant_B_accuracy_percent=100*sum(r.get('answer')=='B' for r in records)/len(records) if name!='detection_test64' else None)
        print(json.dumps(dict(event='grounding_dataset_frozen',dataset=name,**summaries[name])),flush=True)
    sources=('scripts/prepare_image_grounding_v1.py','scripts/run_image_grounding_v1.py')
    protocol=dict(schema_version=1,campaign='image_grounding_v1',seed=SEED,models=jobs,unavailable=unavailable,
        datasets=artifacts,data_checks=summaries,conditions=['correct','shuffled','text_only'],
        public_generation=dict(max_new_tokens=64,max_context=4096,do_sample=False,num_beams=1,maximum_batch_size=8),
        detection_generation=dict(max_new_tokens=256,max_context=4096,do_sample=False,num_beams=1,batch_size=1),
        public_source_plan_sha256=sha(ROOT/'configs/eval/public_benchmark_plan_v1.json'),
        original_public_sources=public_plan['source_sha256'],harness=read(ROOT/'configs/eval/vlm_benchmarks_v1.json')['harness'],
        bootstrap=dict(seed=20261130,repetitions=20000,confidence=.95,unit='original decoded RGB image cluster',scope='test examples conditional on fixed trained weights; one training seed'),
        source_sha256={name:sha(ROOT/name) for name in sources},no_training=True)
    freeze(BASE/'protocol.json',protocol)
    print(json.dumps(dict(event='grounding_prepared',models=len(jobs),unavailable=unavailable)),flush=True)

if __name__=='__main__':main()
