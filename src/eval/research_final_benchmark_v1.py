"""Load final DET R1–R6 through their original, proof-bound constructors."""
from __future__ import annotations
import copy,hashlib,inspect,json,re
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from src.eval.research_benchmark_model_v1 import MARKER,ResearchCheckpointVLM,prepare_interleaved


class FinalCheckpointVLM(ResearchCheckpointVLM):
    def __init__(self,run,*,max_new_tokens=64,max_context=4096):
        from src.utils import research_stock_determinism as stock
        stock.bootstrap_environment()
        run=Path(run).resolve(strict=True)
        config=json.loads((run/'resolved_config.json').read_text())
        proof=json.loads((run/'native_reload_proof.json').read_text())
        if proof['status']!='passed' or proof['mismatches']:
            raise ValueError('Completed final checkpoint with passed native proof required')
        args=SimpleNamespace(**config)
        checkpoint=run/'best/state.pt'
        if 'qlora_baseline_execution' in config:
            from src.utils.research_qlora_baseline_v1 import phase_engine
            model,_,inference,_,info=phase_engine().construct(args,checkpoint,recovery=True)
        elif 'common_pool_execution' in config:
            from src.utils.research_common_pool_training_v1 import construct
            model,_,inference,_,info=construct(args,checkpoint,recovery=True)
        elif 'detection_execution' in config:
            from src.utils.research_detection_training_v1 import construct
            model,_,inference,_,info=construct(args,checkpoint,detection_weights=True)
        else:
            raise ValueError('Only final R1–R6 DET checkpoints are accepted')
        if info['source_sha256']!=proof['checkpoint_sha256']:
            raise ValueError('Checkpoint SHA differs from independent training proof')
        inference.freeze_for_generation(model)
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError('Benchmark must have no trainable parameters')
        model.args=copy.copy(model.args)
        model.args.max_length=max_context
        self.model=model
        self.native_inference=inference
        self.max_new_tokens=max_new_tokens
        self.loading=dict(backend='final_R1_R6_original_constructor_v1',run=str(run),
            checkpoint=str(checkpoint.resolve()),checkpoint_sha256=info['source_sha256'],
            learned_tensors_exactly_restored=info['learned_tensors_exactly_loaded'],
            max_context=max_context,max_new_tokens=max_new_tokens,training_context=config['max_length'],
            model_ref=info['model_ref'],vision_ref=info['vision_ref'],cache_fingerprint=info['cache_fingerprint'],
            training_weights_changed=False)

    def generate_many(self,messages):
        """Native greedy batches; additive banks accept only equal-length input.

        Their sinusoidal positions use absolute sequence columns. Exact-length
        grouping avoids any shift, without modifying frozen training code.
        """
        import torch
        prepared=[prepare_interleaved(self.model,message,self.max_new_tokens) for message in messages]
        maximum=max(p['prefill_tokens'] for p in prepared)
        additive=hasattr(self.model.args,'additive_execution')
        if additive and any(p['prefill_tokens']!=maximum for p in prepared):
            raise ValueError('Additive branches require exact-length batches; positional padding forbidden')
        sample=prepared[0]['inputs_embeds']
        embeddings=sample.new_zeros(len(prepared),maximum,sample.shape[-1])
        valid=torch.zeros(len(prepared),maximum,device=sample.device,dtype=torch.bool)
        visual=torch.zeros_like(valid)
        for i,item in enumerate(prepared):
            length=item['prefill_tokens']
            embeddings[i,-length:]=item['inputs_embeds'][0]
            valid[i,-length:]=True
            visual[i,-length:]=item['modality_mask'][0]
        if additive:
            from src.model.research_additive_visual_v1 import set_modality_mask
        else:
            from src.model.research_moe import set_modality_mask
        set_modality_mask(self.model.base,visual,valid)
        positions=valid.long().cumsum(-1)-1
        positions.masked_fill_(~valid,0)
        kwargs=dict(inputs_embeds=embeddings,attention_mask=valid,position_ids=positions,
            do_sample=False,num_beams=1,max_new_tokens=self.max_new_tokens,use_cache=True,
            return_dict_in_generate=True,output_scores=True,pad_token_id=self.model.tokenizer.pad_token_id)
        if 'logits_to_keep' in inspect.signature(self.model.base.forward).parameters:kwargs['logits_to_keep']=1
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            generated=self.model.base.generate(**kwargs)
        for scores in generated.scores:
            if torch.isnan(scores).any() or torch.isposinf(scores).any() or not torch.isfinite(scores).any(-1).all():
                raise FloatingPointError('Invalid benchmark generation logits')
        steps=len(generated.scores)
        stop=self.model.base.generation_config.eos_token_id
        stop=set(stop if isinstance(stop,(list,tuple)) else [stop])
        if self.model.model_ref['repo']=='ai-sage/GigaChat3.1-10B-A1.8B-bf16':stop.add(128001)
        result=[]
        for i,item in enumerate(prepared):
            ids=generated.sequences[i,-steps:].cpu().tolist() if steps else []
            end=next((j+1 for j,value in enumerate(ids) if value in stop),len(ids))
            ids=ids[:end]
            result.append(dict(prediction=self.model.tokenizer.decode(ids,skip_special_tokens=True).strip(),
                generated_tokens=len(ids),generated_token_ids=ids,
                **{k:item[k] for k in ('prefill_tokens','visual_token_counts','prompt_sha256')}))
        return result


class BufferedBenchmarkAdapter:
    """Batch generation while preserving the official runtime's durable journal.

    Groups have identical prefill lengths, stable original order within length.
    The complete group plan is bound to the per-dataset prediction protocol.
    Each model call sees only official image/text messages, never answer fields.
    """
    def __init__(self,model,dataset,*,batch_size=8,budget=None):
        self.model=model
        self.dataset=dataset
        self.batch_size=batch_size
        self.cursor=0
        self.buffer={}
        self.messages=[]
        paths=[]
        for ordinal in range(len(dataset.data)):
            if budget and ordinal%32==0:budget.ensure(256*2**20)
            message=dataset.build_prompt(dataset.data.iloc[ordinal])
            self.messages.append(message)
            paths.extend(item['value'] for item in message if item['type']=='image')
        unique=list(dict.fromkeys(paths))
        feature_lengths={}
        for offset in range(0,len(unique),16):
            if budget:budget.ensure(256*2**20)
            names=unique[offset:offset+16]
            features=model.model.cache.get_many(names,model.model.encode)
            feature_lengths.update({name:len(feature) for name,feature in zip(names,features,strict=True)})
        self.lengths=[interleaved_length(model.model,message,feature_lengths) for message in self.messages]
        buckets=defaultdict(list)
        for i,length in enumerate(self.lengths):buckets[length].append(i)
        self.groups=[]
        self.group_for={}
        for bucket in buckets.values():
            for offset in range(0,len(bucket),batch_size):
                group=bucket[offset:offset+batch_size]
                self.groups.append(group)
                for ordinal in group:self.group_for[ordinal]=group
        self.plan=dict(strategy='stable exact prefill length, no padding; official journal order preserved',
            maximum_batch_size=batch_size,groups_sha256=hashlib.sha256(json.dumps(self.groups).encode()).hexdigest(),
            prefill_lengths_sha256=hashlib.sha256(json.dumps(self.lengths).encode()).hexdigest(),
            groups=len(self.groups),records=len(self.messages),
            mean_batch_size=len(self.messages)/len(self.groups))

    def seek(self,completed):
        self.cursor=completed

    def generate(self,message):
        index=self.cursor
        if index not in self.buffer:
            ordinals=self.group_for[index]
            messages=[self.messages[i] for i in ordinals]
            outputs=self.model.generate_many(messages)
            if len(outputs)!=len(ordinals):raise ValueError('Batch output count differs')
            for i,prompt,result in zip(ordinals,messages,outputs,strict=True):
                result['generation_batch_ordinals']=ordinals
                self.buffer[i]=(prompt,result)
        prompt,result=self.buffer.pop(index)
        if prompt!=message:raise ValueError('Buffered official prompt differs from journal prompt')
        self.cursor+=1
        return result


def interleaved_length(model,message,feature_lengths):
    """Same image-marker tokenization as prepare_interleaved, without GPU inputs."""
    pieces=[];paths=[]
    for item in message:
        if item['type']=='text':
            if MARKER in item['value']:raise ValueError('Reserved marker collision')
            pieces.append(item['value'])
        elif item['type']=='image':
            pieces.append(f'{MARKER}{len(paths)}]\n');paths.append(item['value'])
        else:raise ValueError('Only image/text inputs supported')
    prompt=model.tokenizer.apply_chat_template([{'role':'user','content':''.join(pieces)}],
        tokenize=False,add_generation_prompt=True)
    parts=re.split(r'(\[BENCHMARK_IMAGE_\d+\])',prompt)
    tokens=[p for p in parts if re.fullmatch(r'\[BENCHMARK_IMAGE_\d+\]',p)]
    if tokens!=[f'{MARKER}{i}]' for i in range(len(paths))]:raise ValueError('Template changed image order')
    length=0;image=0
    for part in parts:
        if re.fullmatch(r'\[BENCHMARK_IMAGE_\d+\]',part):length+=feature_lengths[paths[image]];image+=1
        elif part:length+=len(model.tokenizer.encode(part,add_special_tokens=False))
    return length
