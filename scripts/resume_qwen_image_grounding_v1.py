#!/usr/bin/env python3
"""Bind native resize counts and repair only unexecuted nonrectangular batches."""
from __future__ import annotations
import collections, concurrent.futures, hashlib, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_image_grounding_v1 import read,sha,atomic,freeze,rows
from scripts.prepare_qwen_image_grounding_v1 import BASE,SOURCE
import scripts.run_qwen_image_grounding_v1 as worker

def native_metadata():
    path=BASE/'native_image_metadata.json'
    if path.exists():return read(path)['images']
    import torch
    from transformers import AutoProcessor
    from PIL import Image,ImageOps
    from src.dataset.vision_cache import image_content_hash
    torch.set_num_threads(2)
    processor=AutoProcessor.from_pretrained(str(SOURCE),local_files_only=True,trust_remote_code=False,
        min_pixels=4*28*28,max_pixels=729*28*28)
    records=[]
    for name in worker.DATASETS:records.extend(read(worker.ORIGINAL/'data'/(name+'.json'))['records'])
    images={r['image']['path']:r['image'] for r in records}
    def process(item):
        file,old=item
        with Image.open(file) as original:image=ImageOps.exif_transpose(original).convert('RGB')
        assert image_content_hash(image)==old['rgb_sha256']
        data=processor.image_processor(images=[image],return_tensors='pt');image.close()
        grid=data['image_grid_thw'][0].tolist();tokens=int(data['image_grid_thw'].prod(-1)[0])//int(processor.image_processor.merge_size)**2
        return file,dict(rgb_sha256=old['rgb_sha256'],native_visual_tokens=tokens,
            giga_cached_visual_tokens=old['visual_tokens'],image_grid_thw=grid)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:result=dict(pool.map(process,images.items()))
    atomic(path,dict(images=result,images_with_different_token_count=sum(v['native_visual_tokens']!=v['giga_cached_visual_tokens'] for v in result.values()),
        policy='Actual unchanged NativeHFVLM processor: min4/max729 tokens; no pixels or questions changed'))
    return result

def main():
    images=native_metadata()
    spec=dict(schema_version=1,reason='Native processor and donor cache differ on a few very small images; group actual native lengths',
        original_protocol_sha256=sha(BASE/'protocol.json'),metadata_sha256=sha(BASE/'native_image_metadata.json'),
        extension_source_sha256=sha(Path(__file__)),original_worker_sha256=sha(ROOT/'scripts/run_qwen_image_grounding_v1.py'),
        policy='Keep completed answers and original intended groups; split intended groups by actual native input length, max8, no padding')
    freeze(BASE/'execution_extension.json',spec)
    by_question={}
    for name in worker.DATASETS:
        records=read(worker.ORIGINAL/'data'/(name+'.json'))['records']
        for r in records:by_question[name,r['ordinal']]=r
    original_generate=worker.generate_many
    def generate(native,messages,expected,*,max_new_tokens):
        corrected=[];buckets=collections.defaultdict(list)
        for i,(message,image) in enumerate(zip(messages,expected,strict=True)):
            image=None if image is None else dict(image)
            if image is not None:
                file=next(m['value'] for m in message if m['type']=='image')
                if file in images:image['visual_tokens']=images[file]['native_visual_tokens']
            corrected.append(image)
            length=worker.input_length(native,message,0 if image is None else image['visual_tokens'])
            buckets[length].append(i)
        output=[None]*len(messages)
        for length,group in buckets.items():
            generated=original_generate(native,[messages[i] for i in group],[corrected[i] for i in group],max_new_tokens=max_new_tokens)
            for i,value in zip(group,generated,strict=True):
                value['actual_input_audit']['native_resize_extension']=True
                value['actual_input_audit']['actual_batch_text_sha256']=[hashlib.sha256(''.join(m['value'] for m in messages[j] if m['type']=='text').encode()).hexdigest() for j in group]
                output[i]=value
            batch=dict(text_sha256=[hashlib.sha256(''.join(m['value'] for m in messages[i] if m['type']=='text').encode()).hexdigest() for i in group],
                input_RGB=[None if corrected[i] is None else corrected[i].get('rgb_sha256') for i in group],
                actual_prefill_length=length,batch_size=len(group),no_padding=True)
            with (BASE/'actual_batching_extension.jsonl').open('a') as handle:handle.write(json.dumps(batch)+'\n')
        return output
    worker.generate_many=generate
    original_append=worker.append
    def append(path,values):
        for value in values:
            r=by_question[value['dataset'],value['ordinal']]
            native_count=images[r['image']['path']]['native_visual_tokens']
            old_original=value['original_visual_tokens'];old_input=value['input_visual_tokens']
            old_difference=value['prefill_token_difference']
            grouping=read(Path(path).parent/'grouping.json')
            planned_control=grouping['prefill_lengths'][r['ordinal']]
            original_native_prefill=planned_control-old_difference+(native_count-old_original)
            value.update(giga_original_visual_tokens=old_original,giga_input_visual_tokens=old_input,
                input_visual_tokens=sum(value['visual_token_counts']),original_visual_tokens=native_count,
                prefill_token_difference=value['prefill_tokens']-original_native_prefill,
                execution_extension_sha256=sha(BASE/'execution_extension.json'))
        original_append(path,values)
    worker.append=append
    worker.main()

if __name__=='__main__':main()
