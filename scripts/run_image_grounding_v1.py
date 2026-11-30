#!/usr/bin/env python3
"""Actual paired final-checkpoint inference, with durable per-example resume."""
from __future__ import annotations
import argparse,collections,copy,hashlib,importlib.metadata,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from scripts.prepare_image_grounding_v1 import BASE,DATASETS,read,rows,sha,digest,atomic,freeze

def intervene(record,records,mapping,condition):
    message=copy.deepcopy(record['message'])
    target=records[mapping[record['ordinal']]['target_ordinal']] if condition=='shuffled' else record
    if condition=='text_only':message=[m for m in message if m['type']!='image'];image=None
    else:
        for item in message:
            if item['type']=='image':item['value']=target['image']['path']
        image=target['image']
    text=''.join(m['value'] for m in message if m['type']=='text')
    if hashlib.sha256(text.encode()).hexdigest()!=record['text_sha256']:raise ValueError('Question/options changed')
    if condition=='shuffled' and image['rgb_sha256']==record['image']['rgb_sha256']:raise ValueError('RGB-fixed point')
    if condition=='text_only' and (any(m['type']=='image' for m in message) or '[BENCHMARK_IMAGE_' in text or '[RESEARCH_IMAGE]' in text):raise ValueError('Not true text only')
    return message,image

def journal(path,records,protocol_sha):
    if not path.exists():return {}
    raw=path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        prefix=raw[:raw.rfind(b'\n')+1]
        atomic(path.with_name('truncated_tail_recovery.json'),dict(discarded_bytes=len(raw)-len(prefix),old_sha256=sha(path)))
        path.write_bytes(prefix)
    values=rows(path);result={}
    for value in values:
        i=value['ordinal']
        if i in result or value['protocol_sha256']!=protocol_sha or value['index']!=records[i]['index']:raise ValueError('Journal identity/protocol differs')
        result[i]=value
    return result

def append(path,values):
    with path.open('a') as handle:
        for value in values:handle.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n')
        handle.flush();os.fsync(handle.fileno())

def score_public(dataset,records,answers,directory,name):
    from src.eval.vlm_benchmark_runtime_v1 import choose,evaluate_official,json_metrics
    from vlmeval.smp import dump
    table=dataset.data.copy();table['prediction']=[answers[i]['prediction'] for i in range(len(records))]
    for col in ('image','image_path'):
        if col in table:table=table.drop(columns=[col])
    file=directory/'predictions.xlsx';dump(table,str(file))
    metrics=json_metrics(evaluate_official(dataset,file,choose(names=[name])[0],judge_workers=2))
    accuracy=100*sum(answers[i]['score'] for i in range(len(records)))/len(records)
    official=100*metrics[0]['Overall']
    if abs(official-accuracy)>1e-7:raise ValueError(f'Per-example official extractor and full official scorer disagree: {accuracy} {official}')
    return dict(accuracy_percent=accuracy,official_metrics=metrics)

def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--method',choices=('R2','R5','R6'),required=True)
    parser.add_argument('--probe-only',action='store_true');args=parser.parse_args()
    protocol=read(BASE/'protocol.json');protocol_sha=sha(BASE/'protocol.json')
    for name,value in protocol['source_sha256'].items():
        if sha(ROOT/name)!=value:raise ValueError('Grounding inference source changed: '+name)
    for name,value in protocol['original_public_sources'].items():
        if sha(ROOT/name)!=value:raise ValueError('Original frozen public source changed: '+name)
    import torch
    from src.eval.research_final_benchmark_v1 import FinalCheckpointVLM,interleaved_length
    from src.eval.research_benchmark_model_v1 import prepare_interleaved
    from scripts.run_public_benchmark_model_v1 import native_replay
    from scripts.prepare_public_benchmarks_v1 import setup_data
    from src.eval.research_detection_v1 import score_record,aggregate
    job=next(j for j in protocol['models'] if j['method']==args.method)
    output=BASE/'models'/args.method;output.mkdir(parents=True,exist_ok=True)
    print(json.dumps(dict(event='loading_grounding_checkpoint',method=args.method,checkpoint=job['checkpoint'])),flush=True)
    adapter=FinalCheckpointVLM(ROOT/job['run'],max_new_tokens=64,max_context=4096)
    if adapter.loading['checkpoint_sha256']!=job['checkpoint_sha256']:raise ValueError('Loaded checkpoint changed')
    atomic(output/'model_loading.json',adapter.loading);native_replay(adapter,ROOT/job['run'],output)
    packages={n:importlib.metadata.version(n) for n in ('torch','transformers','peft','bitsandbytes','pandas','numpy')}
    builder,budget=setup_data()
    from vlmeval.dataset.utils.multiple_choice import extract_answer_from_item
    native_generate=adapter.model.base.generate
    captured=[];expected_text_ids=None
    def audited_generate(*positional,**kwargs):
        inputs=kwargs['inputs_embeds'];attention=kwargs['attention_mask']
        if inputs.device.type!='cuda':raise ValueError('Model generation must execute on GPU')
        lengths=attention.sum(-1).cpu().tolist()
        if expected_text_ids is not None:
            embedding=adapter.model.base.get_input_embeddings()
            for i,ids in enumerate(expected_text_ids):
                if lengths[i]!=len(ids):raise ValueError('Hidden tokens in text_only actual input')
                reference=embedding(torch.tensor(ids,device=inputs.device,dtype=torch.long))
                if not torch.equal(inputs[i,-len(ids):],reference.to(inputs.dtype)):
                    raise ValueError('text_only actual embeddings differ from text token embeddings')
        captured.append(dict(device=str(inputs.device),input_shape=list(inputs.shape),valid_lengths=lengths,
            text_only_embeddings_exact=expected_text_ids is not None))
        return native_generate(*positional,**kwargs)
    adapter.model.base.generate=audited_generate
    probe_values=[]
    for name in DATASETS:
        spec=protocol['datasets'][name]
        if sha(BASE/spec['records'])!=spec['records_sha256'] or sha(BASE/spec['permutation'])!=spec['permutation_sha256']:raise ValueError('Frozen data/permutation changed')
        records=read(BASE/spec['records'])['records'];mapping=read(BASE/spec['permutation'])['rows']
        dataset=None if name=='detection_test64' else builder(name)
        old_directory=Path(job['output'])/name
        old_answers=rows(old_directory/'predictions.jsonl') if dataset is not None else []
        old_by={r['ordinal']:r for r in old_answers}
        feature_lengths={r['image']['path']:r['image']['visual_tokens'] for r in records}
        for condition in ('correct','shuffled','text_only'):
            directory=output/name/condition;directory.mkdir(parents=True,exist_ok=True)
            messages=[];images=[];lengths=[]
            for record in records:
                message,image=intervene(record,records,mapping,condition);messages.append(message);images.append(image)
                lengths.append(interleaved_length(adapter.model,message,feature_lengths))
            buckets=collections.defaultdict(list)
            for i,length in enumerate(lengths):buckets[length].append(i)
            groups=[bucket[start:start+8] for bucket in buckets.values() for start in range(0,len(bucket),8)] if dataset is not None else [[i] for i in range(len(records))]
            cell=dict(protocol_sha256=protocol_sha,method=args.method,dataset=name,condition=condition,
                checkpoint_sha256=job['checkpoint_sha256'],source_data_sha256=spec['source_sha256'],
                permutation_sha256=spec['permutation_sha256'],grouping_sha256=digest(groups),
                max_new_tokens=64 if dataset is not None else 256,packages=packages)
            freeze(directory/'protocol.json',cell);freeze(directory/'grouping.json',dict(groups=groups,prefill_lengths=lengths))
            cell_sha=sha(directory/'protocol.json');path=directory/'predictions.jsonl'
            done=journal(path,records,cell_sha)
            reuse=False
            if dataset is not None and condition=='correct':
                original_protocol=read(old_directory/'protocol.json')
                if original_protocol['packages']!=packages:raise ValueError('Public package versions differ; explicit re-evaluation decision required')
                original_groups=read(old_directory/'inference_grouping.json')['groups']
                if original_groups!=groups:raise ValueError('Original correct batch grouping differs')
                tested=sorted(set((0,len(groups)//2,len(groups)-1)))
                comparisons=[]
                for group_index in tested:
                    group=groups[group_index];actual=adapter.generate_many([messages[i] for i in group])
                    for i,value in zip(group,actual,strict=True):
                        expected=old_by[i]
                        comparisons.append(dict(ordinal=i,index=records[i]['index'],
                            token_ids_exact=value['generated_token_ids']==expected['generated_token_ids'],
                            prediction_exact=value['prediction']==expected['prediction'],
                            prompt_sha256_exact=value['prompt_sha256']==expected['prompt_sha256']))
                reuse=all(all(v[k] for k in ('token_ids_exact','prediction_exact','prompt_sha256_exact')) for v in comparisons)
                atomic(directory/'correct_replay_verification.json',dict(status='passed' if reuse else 'mismatch_fresh_correct_required',
                    comparisons=comparisons,source_predictions_sha256=sha(old_directory/'predictions.jsonl'),
                    checkpoint_sha256=job['checkpoint_sha256'],original_protocol_sha256=sha(old_directory/'protocol.json')))
                print(json.dumps(dict(event='correct_replay',method=args.method,dataset=name,records=len(comparisons),reuse=reuse)),flush=True)
            generation_start=time.time()
            if args.probe_only:groups=groups[:2]
            for group in groups:
                if all(i in done for i in group):continue
                budget.ensure(64*2**20)
                if reuse:
                    generated=[dict(old_by[i],correct_source='verified_previous_public_GPU_journal') for i in group]
                elif dataset is not None:
                    expected_text_ids=None
                    if condition=='text_only':
                        expected_text_ids=[adapter.model.tokenizer.encode(adapter.model.tokenizer.apply_chat_template(
                            [{'role':'user','content':''.join(m['value'] for m in messages[i])}],tokenize=False,add_generation_prompt=True),add_special_tokens=False) for i in group]
                    generated=adapter.generate_many([messages[i] for i in group])
                    audit=captured[-1]
                    for i,value in zip(group,generated,strict=True):
                        assert value['prefill_tokens']==lengths[i]
                        assert sum(value['visual_token_counts'])==(images[i]['visual_tokens'] if images[i] else 0)
                        value['actual_input_audit']=audit
                else:
                    generated=[]
                    for i in group:
                        source=records[i]
                        public=dict(record_id=source['index'],question=source['question'],image_paths=[] if images[i] is None else [images[i]['path']],
                            image_hashes=[] if images[i] is None else [images[i]['rgb_sha256']])
                        expected_text_ids=None
                        if condition=='text_only':
                            prompt=adapter.model.tokenizer.apply_chat_template([{'role':'user','content':source['question']}],tokenize=False,add_generation_prompt=True)
                            expected_text_ids=[adapter.model.tokenizer.encode(prompt,add_special_tokens=False)]
                            assert '[RESEARCH_IMAGE]' not in prompt and '[BENCHMARK_IMAGE_' not in prompt
                        value=adapter.native_inference.generate_prediction(adapter.model,public,max_new_tokens=256)
                        assert value['visual_tokens']==(images[i]['visual_tokens'] if images[i] else 0)
                        value['actual_input_audit']=captured[-1];generated.append(value)
                values=[]
                for i,value in zip(group,generated,strict=True):
                    record=records[i]
                    if dataset is not None:
                        item=dict(question=record['question'],prediction=value['prediction'],**record['options'])
                        choice=extract_answer_from_item(None,item,dataset_name=name)['opt']
                        value.update(choice=choice,choice_valid=choice in record['options'],score=int(choice==record['answer']))
                    else:
                        value['detection_score']=score_record(record['record'],value['prediction'])
                    value.update(ordinal=i,index=record['index'],protocol_sha256=cell_sha,method=args.method,dataset=name,condition=condition,
                        text_sha256=record['text_sha256'],source_image_id=record['source_image_id'],source_rgb_sha256=record['image']['rgb_sha256'],
                        substituted_image_id=records[mapping[i]['target_ordinal']]['source_image_id'] if condition=='shuffled' else record['source_image_id'] if condition=='correct' else None,
                        input_rgb_sha256=images[i]['rgb_sha256'] if images[i] else None,
                        input_visual_tokens=images[i]['visual_tokens'] if images[i] else 0,
                        original_visual_tokens=record['image']['visual_tokens'],prefill_token_difference=lengths[i]-interleaved_length(adapter.model,record['message'],feature_lengths))
                    if i in done:
                        if done[i]['generated_token_ids']!=value['generated_token_ids']:raise ValueError('Partial-group resume replay differs')
                        continue
                    values.append(value)
                    if len([p for p in probe_values if p['dataset']==name and p['condition']==condition])<3:
                        probe={k:value[k] for k in ('method','dataset','condition','index','source_image_id','substituted_image_id','text_sha256','input_visual_tokens','prediction')}
                        probe_values.append(probe);print(json.dumps(dict(event='grounding_probe',**probe),ensure_ascii=False),flush=True)
                append(path,values);done.update({v['ordinal']:v for v in values})
                atomic(directory/'progress.json',dict(completed=len(done),total=len(records),updated_unix=time.time()))
                print(json.dumps(dict(event='grounding_progress',method=args.method,dataset=name,condition=condition,completed=len(done),total=len(records))),flush=True)
            expected_text_ids=None
            atomic(output/'probes.json',probe_values)
            if args.probe_only:continue
            if len(done)!=len(records):raise ValueError('Incomplete condition cannot be scored')
            # A sorted copy is convenient for independently paired analysis; the durable journal is untouched.
            (directory/'predictions_sorted.jsonl').write_text(''.join(json.dumps(done[i],ensure_ascii=False)+'\n' for i in range(len(records))))
            metrics=score_public(dataset,records,done,directory,name) if dataset is not None else aggregate([done[i]['detection_score'] for i in range(len(records))])
            atomic(directory/'summary.json',dict(status='completed',records=len(done),correct_reused=reuse,
                protocol_sha256=cell_sha,predictions_sha256=sha(path),metrics=metrics,elapsed_seconds=time.time()-generation_start))
            print(json.dumps(dict(event='grounding_cell_completed',method=args.method,dataset=name,condition=condition,metrics=metrics)),flush=True)
    if not args.probe_only:atomic(output/'completed.json',dict(status='completed',method=args.method,protocol_sha256=protocol_sha,checkpoint_sha256=job['checkpoint_sha256']))

if __name__=='__main__':main()
