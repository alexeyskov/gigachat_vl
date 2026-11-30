#!/usr/bin/env python3
"""Resumable native Qwen positive control using the frozen image assignments."""
from __future__ import annotations
import collections, fcntl, gc, hashlib, importlib.metadata, json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from scripts.prepare_image_grounding_v1 import read, rows, sha, atomic, freeze, digest
from scripts.prepare_qwen_image_grounding_v1 import BASE, SOURCE, OLD, REPO, REV
from scripts.run_image_grounding_v1 import intervene, journal, append, score_public
ORIGINAL = ROOT/'research_results/image_grounding_v1'
DATASETS = ('RealWorldQA', 'MMStar', 'detection_test64')
CONDITIONS = ('correct', 'shuffled', 'text_only')

def event(name, **values):
    print(json.dumps(dict(event=name, **values), ensure_ascii=False), flush=True)

def prompt_for(native, message):
    content = [dict(type=m['type'], **({'text': m['value']} if m['type']=='text' else {})) for m in message]
    return native.processor.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True)

def input_length(native, message, visual_tokens):
    prompt = prompt_for(native, message)
    if visual_tokens:
        assert prompt.count('<|image_pad|>')==1
        prompt = prompt.replace('<|image_pad|>', '<|image_pad|>'*visual_tokens)
    return len(native.processor.tokenizer.encode(prompt, add_special_tokens=False))

def generate_many(native, messages, images_expected, *, max_new_tokens):
    """Native processor, vision encoder and language model; exact-length batches."""
    import torch
    from PIL import Image, ImageOps
    from src.dataset.vision_cache import image_content_hash
    prompts = [prompt_for(native,m) for m in messages]
    images = []
    for message, expected in zip(messages, images_expected, strict=True):
        paths = [m['value'] for m in message if m['type']=='image']
        assert len(paths)==(0 if expected is None else 1)
        for path in paths:
            with Image.open(path) as original:
                image = ImageOps.exif_transpose(original).convert('RGB')
            if expected.get('rgb_sha256'):
                assert image_content_hash(image)==expected['rgb_sha256']
            images.append(image)
    inputs = native.processor(text=prompts, images=images or None, return_tensors='pt', padding=False)
    for image in images:image.close()
    sequence_length = inputs['input_ids'].shape[1]
    assert sequence_length+max_new_tokens<=4096
    assert bool((inputs['attention_mask']==1).all()), 'Padding is forbidden'
    expected_lengths = [input_length(native,m,0 if im is None else im['visual_tokens']) for m,im in zip(messages,images_expected)]
    assert all(value==sequence_length for value in expected_lengths), (sequence_length,expected_lengths)
    counts = []
    if 'image_grid_thw' in inputs:
        merge=int(native.processor.image_processor.merge_size)
        counts=(inputs['image_grid_thw'].prod(-1)//merge**2).tolist()
        assert counts==[im['visual_tokens'] for im in images_expected]
    text_only = all(im is None for im in images_expected)
    image_keys=[k for k in inputs if 'pixel' in k or 'grid' in k or 'image' in k or 'video' in k]
    specials = {native.processor.tokenizer.convert_tokens_to_ids(s) for s in
                ('<|image_pad|>','<|video_pad|>','<|vision_start|>','<|vision_end|>')}
    special_counts = [sum(int((row==token).sum()) for token in specials) for row in inputs['input_ids']]
    if text_only:
        assert not image_keys and not counts and special_counts==[0]*len(messages)
    inputs=inputs.to(native.device)
    assert inputs['input_ids'].device.type=='cuda'
    start=time.monotonic()
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        output=native.model.generate(**inputs,do_sample=False,num_beams=1,max_new_tokens=max_new_tokens,
            use_cache=True,return_dict_in_generate=True,output_scores=False,
            pad_token_id=native.processor.tokenizer.pad_token_id)
    eos=native.model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    results=[]
    for i,sequence in enumerate(output.sequences):
        ids=sequence[sequence_length:].detach().cpu().tolist()
        stop=next((n+1 for n,t in enumerate(ids) if t in eos),len(ids));ids=ids[:stop]
        results.append(dict(prediction=native.processor.tokenizer.decode(ids,skip_special_tokens=True).strip(),
            generated_token_ids=ids,generated_tokens=len(ids),prefill_tokens=sequence_length,
            visual_token_counts=[] if text_only else [counts[i]],
            prompt_sha256=hashlib.sha256(prompts[i].encode()).hexdigest(),
            actual_input_audit=dict(device=str(inputs['input_ids'].device),input_shape=list(inputs['input_ids'].shape),
                visual_keys=image_keys,image_special_token_count=special_counts[i],
                true_text_only_actual_inputs=text_only),batch_generation_seconds=time.monotonic()-start))
    return results

def main():
    BASE.mkdir(parents=True,exist_ok=True)
    own=(BASE/'.run.lock').open('a');fcntl.flock(own,fcntl.LOCK_EX)
    if (BASE/'completed.json').exists():return
    while not (BASE/'source_ready.json').exists():
        atomic(BASE/'progress.json',dict(status='waiting_for_pinned_source',updated_unix=time.time()));time.sleep(10)
    lock=(ROOT/'runs/research/budget18_queue_state_v1.lock').open('a')
    atomic(BASE/'progress.json',dict(status='waiting_for_GPU_admission',updated_unix=time.time()))
    fcntl.flock(lock,fcntl.LOCK_EX)
    source=read(BASE/'source_manifest.json')
    assert (source['repo'],source['revision'])==(REPO,REV)
    for file in source['files']:
        assert Path(file['path']).stat().st_size==file['bytes'] and sha(file['path'])==file['sha256']
    atomic(BASE/'progress.json',dict(status='loading_native_model',updated_unix=time.time()))
    import torch
    from transformers import set_seed
    from src.eval.research_hf_vlm_v1 import NativeHFVLM
    from src.eval.research_detection_v1 import score_record,aggregate
    from scripts.prepare_public_benchmarks_v1 import setup_data
    set_seed(42);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=True
    native=NativeHFVLM(str(SOURCE),quantization='nf4',max_visual_tokens=729,max_new_tokens=64,max_context=4096)
    assert native.loading['model_type']=='qwen2_5_vl' and not native.loading['vision_quantized']
    atomic(BASE/'model_loading.json',native.loading)
    builder,budget=setup_data()
    from vlmeval.dataset.utils.multiple_choice import extract_answer_from_item
    # Reproduce the original native baseline and test our batched wrapper at B1.
    original=rows(OLD/'predictions.jsonl')[0]
    message=[dict(type='image',value=original['image_paths'][0]),dict(type='text',value=original['question'])]
    replay=native.generate(message)
    assert replay['generated_token_ids']==original['generated_token_ids'] and replay['prediction']==original['prediction']
    batch_replay=generate_many(native,[message],[dict(visual_tokens=replay['visual_token_counts'][0])],max_new_tokens=64)[0]
    assert batch_replay['generated_token_ids']==replay['generated_token_ids'] and batch_replay['prediction']==replay['prediction']
    atomic(BASE/'native_baseline_replay.json',dict(status='passed',old_predictions_sha256=sha(OLD/'predictions.jsonl'),
        original_generated_token_ids_exact=True,batch_wrapper_B1_token_ids_exact=True,index=original['record_id']))
    old_protocol=read(ORIGINAL/'protocol.json')
    prepared={};mappings={};checks={}
    for name in DATASETS:
        spec=old_protocol['datasets'][name]
        assert sha(ORIGINAL/spec['records'])==spec['records_sha256']
        assert sha(ORIGINAL/spec['permutation'])==spec['permutation_sha256']
        prepared[name]=read(ORIGINAL/spec['records'])['records'];mappings[name]=read(ORIGINAL/spec['permutation'])['rows']
        checks[name]=dict(**spec,original_protocol_sha256=sha(ORIGINAL/'protocol.json'))
    # All modes get actual GPU probes before we freeze and start the full journals.
    probes=[]
    for name in DATASETS:
        for condition in CONDITIONS:
            for record in prepared[name][:2]:
                message,image=intervene(record,prepared[name],mappings[name],condition)
                value=generate_many(native,[message],[image],max_new_tokens=256 if name=='detection_test64' else 64)[0]
                item=dict(dataset=name,condition=condition,index=record['index'],source_image_id=record['source_image_id'],
                    substituted_image_id=None if image is None else prepared[name][mappings[name][record['ordinal']]['target_ordinal']]['source_image_id'] if condition=='shuffled' else record['source_image_id'],
                    text_sha256=record['text_sha256'],input_visual_tokens=0 if image is None else image['visual_tokens'],**value)
                probes.append(item);event('native_grounding_probe',**item)
    atomic(BASE/'preflight_examples.json',dict(status='passed',examples=probes))
    sources=[Path(__file__),ROOT/'scripts/prepare_qwen_image_grounding_v1.py',ROOT/'src/eval/research_hf_vlm_v1.py',
             ROOT/'scripts/run_image_grounding_v1.py',ROOT/'src/eval/vlm_benchmark_runtime_v1.py']
    protocol=dict(schema_version=1,model=REPO,revision=REV,quantization='NF4 double quant language; BF16 native vision',
        source_manifest_sha256=sha(BASE/'source_manifest.json'),original_grounding_protocol_sha256=sha(ORIGINAL/'protocol.json'),
        seed=42,conditions=list(CONDITIONS),datasets=checks,max_visual_tokens=729,max_context=4096,
        generation=dict(do_sample=False,num_beams=1,MCQ_max_new_tokens=64,detection_max_new_tokens=256,
                        MCQ_batch='max8 exact prefill length, no padding',detection_batch=1),
        bootstrap=old_protocol['bootstrap'],source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        packages={p:importlib.metadata.version(p) for p in ('torch','transformers','bitsandbytes','pandas','numpy')})
    freeze(BASE/'protocol.json',protocol);protocol_sha=sha(BASE/'protocol.json')
    (BASE/'commands.sh').write_text("#!/usr/bin/env bash\n# Run from /workspace/gigachat_vl\nCUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 /tmp/research_benchmark_venv/bin/python scripts/prepare_qwen_image_grounding_v1.py\nCUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 /tmp/research_benchmark_venv/bin/python scripts/run_qwen_image_grounding_v1.py\nCUDA_VISIBLE_DEVICES='' /tmp/research_benchmark_venv/bin/python scripts/report_qwen_image_grounding_v1.py\n")
    for name in DATASETS:
        records=prepared[name];mapping=mappings[name];dataset=None if name=='detection_test64' else builder(name)
        for condition in CONDITIONS:
            directory=BASE/'models'/name/condition;directory.mkdir(parents=True,exist_ok=True)
            if (directory/'summary.json').exists():continue
            pairs=[intervene(r,records,mapping,condition) for r in records]
            lengths=[input_length(native,m,0 if im is None else im['visual_tokens']) for m,im in pairs]
            buckets=collections.defaultdict(list)
            for i,length in enumerate(lengths):buckets[length].append(i)
            groups=([[i] for i in range(len(records))] if dataset is None else
                    [bucket[n:n+8] for bucket in buckets.values() for n in range(0,len(bucket),8)])
            cell=dict(protocol_sha256=protocol_sha,dataset=name,condition=condition,grouping_sha256=digest(groups))
            freeze(directory/'protocol.json',cell);freeze(directory/'grouping.json',dict(groups=groups,prefill_lengths=lengths))
            cell_sha=sha(directory/'protocol.json');path=directory/'predictions.jsonl';done=journal(path,records,cell_sha)
            started=time.time()
            for group in groups:
                if all(i in done for i in group):continue
                budget.ensure(64*2**20)
                generated=generate_many(native,[pairs[i][0] for i in group],[pairs[i][1] for i in group],max_new_tokens=256 if dataset is None else 64)
                values=[]
                for i,value in zip(group,generated,strict=True):
                    r=records[i];image=pairs[i][1];target=mapping[i]
                    value.update(ordinal=i,index=r['index'],protocol_sha256=cell_sha,dataset=name,condition=condition,
                        text_sha256=r['text_sha256'],source_image_id=r['source_image_id'],source_rgb_sha256=r['image']['rgb_sha256'],
                        substituted_image_id=None if image is None else records[target['target_ordinal']]['source_image_id'] if condition=='shuffled' else r['source_image_id'],
                        input_rgb_sha256=None if image is None else image['rgb_sha256'],
                        input_visual_tokens=0 if image is None else image['visual_tokens'],original_visual_tokens=r['image']['visual_tokens'],
                        prefill_token_difference=lengths[i]-input_length(native,r['message'],r['image']['visual_tokens']))
                    if dataset is None:value['detection_score']=score_record(r['record'],value['prediction'])
                    else:
                        choice=extract_answer_from_item(None,dict(question=r['question'],prediction=value['prediction'],**r['options']),dataset_name=name)['opt']
                        value.update(choice=choice,choice_valid=choice in r['options'],score=int(choice==r['answer']))
                    if i in done:
                        assert value['generated_token_ids']==done[i]['generated_token_ids']
                    else:values.append(value)
                append(path,values)
                for value in values:done[value['ordinal']]=value
                progress=dict(status='running',dataset=name,condition=condition,completed=len(done),total=len(records),updated_unix=time.time())
                atomic(directory/'progress.json',progress);atomic(BASE/'progress.json',progress);event('native_grounding_progress',**progress)
            ordered=[done[i] for i in range(len(records))]
            sorted_path=directory/'predictions_sorted.jsonl'
            sorted_path.write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in ordered))
            metrics=aggregate([v['detection_score'] for v in ordered]) if dataset is None else score_public(dataset,records,done,directory,name)
            atomic(directory/'summary.json',dict(status='completed',records=len(records),protocol_sha256=protocol_sha,
                predictions_sha256=sha(path),elapsed_seconds=time.time()-started,metrics=metrics))
            event('native_grounding_cell_completed',dataset=name,condition=condition,metrics=metrics)
    atomic(BASE/'progress.json',dict(status='inference_completed',updated_unix=time.time()))
    del native;gc.collect();torch.cuda.empty_cache()
    fcntl.flock(lock,fcntl.LOCK_UN)
    script=ROOT/'scripts/report_qwen_image_grounding_v1.py'
    while not script.exists():time.sleep(5)
    subprocess.run([sys.executable,str(script)],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
    atomic(BASE/'completed.json',dict(status='completed',protocol_sha256=protocol_sha,completed_unix=time.time()))
    atomic(BASE/'progress.json',dict(status='completed',updated_unix=time.time()))

if __name__=='__main__':main()
