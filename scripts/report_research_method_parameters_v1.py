#!/usr/bin/env python3
"""Count logical R1–R6 parameters from local headers/audits, without Torch/CUDA.

Read only safetensors JSON headers and small training metadata. No tensor payloads,
model construction, downloads or changes to live training/checkpoint contracts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    'smallthinker4': ('SmallThinker', 'Tiiny/SmallThinker-4BA0.6B-Instruct'),
    'lfm25': ('LFM2.5', 'LiquidAI/LFM2.5-8B-A1B'),
    'giga31': ('GigaChat3.1', 'ai-sage/GigaChat3.1-10B-A1.8B-bf16'),
}
BEGIN = '<!-- BEGIN GENERATED PARAMETER TABLES -->'
END = '<!-- END GENERATED PARAMETER TABLES -->'


def read(path):
    return json.loads(Path(path).read_text())


def require_equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f'{label}: observed {actual}, expected {expected}')


def headers(directory):
    tensors = {}
    receipts = []
    for path in sorted(Path(directory).glob('*.safetensors')):
        with path.open('rb') as handle:
            length = struct.unpack('<Q', handle.read(8))[0]
            if not 2 <= length <= 16 * 2**20:
                raise ValueError(f'Unbounded safetensors header: {path}')
            raw = handle.read(length)
        if len(raw) != length:
            raise ValueError(f'Truncated header: {path}')
        header = json.loads(raw)
        header.pop('__metadata__', None)
        if set(tensors) & set(header):
            raise ValueError('Duplicate tensor names across shards')
        tensors.update({name: item['shape'] for name, item in header.items()})
        receipts.append(dict(file=path.name, header_sha256=hashlib.sha256(raw).hexdigest()))
    if not tensors:
        raise ValueError(f'No local safetensors headers: {directory}')
    return tensors, receipts


def count(tensors):
    return sum(math.prod(shape) for shape in tensors.values())


def fraction(value, numerator, denominator):
    result, remainder = divmod(value * numerator, denominator)
    if remainder:
        raise ValueError('Nonuniform expert count')
    return result


def census():
    inventory = {row['repo']: row for row in read(ROOT/'research_results/model_inventory.json')}
    hub = Path(os.environ.get('HF_HUB_CACHE', Path(os.environ.get('HF_HOME', '/workspace/.hf_home'))/'hub'))
    bases = []
    rows = []
    for key, (label, repo) in MODELS.items():
        revision = inventory[repo]['sha']
        directory = hub/('models--'+repo.replace('/', '--'))/'snapshots'/revision
        config = read(directory/'config.json')
        tensors, receipt = headers(directory)
        raw_total = count(tensors)
        excluded = {}
        for name in list(tensors):
            # Buffers are checkpoint tensors, not learned model parameters.
            if (key == 'giga31' and name.startswith('model.layers.26.')) or name.endswith(
                ('.expert_bias', '.e_score_correction_bias')
            ):
                excluded[name] = tensors.pop(name)
        if config.get('tie_word_embeddings') and 'lm_head.weight' in tensors:
            require_equal(tensors['lm_head.weight'], tensors['model.embed_tokens.weight'], 'tied head shape')
            excluded['lm_head.weight'] = tensors.pop('lm_head.weight')
        routed = {name: shape for name, shape in tensors.items() if '.experts.' in name}
        layer_ids = {int(re.search(r'\.layers\.(\d+)\.', name).group(1)) for name in routed}
        layers = len(layer_ids)
        hidden = config['hidden_size']
        experts = config.get('moe_num_primary_experts', config.get('num_experts', config.get('n_routed_experts')))
        top_k = config.get('moe_num_active_primary_experts', config.get('num_experts_per_tok'))
        intermediate = config.get('moe_ffn_hidden_size', config.get('moe_intermediate_size'))
        expert_size = 3 * hidden * intermediate
        require_equal(count(routed), layers * experts * expert_size, key+' native FFN geometry')
        base = count(tensors)
        full_audit = ROOT/f'runs/research/{key}__siglip2__4f__SFT__budget18_s42/trainable_parameters.json'
        require_equal(base, sum(read(full_audit).values()), key+' loaded full-train census')
        active = base - count(routed) + layers * top_k * expert_size
        embedding_parameters = count({n: s for n, s in tensors.items() if n in ('model.embed_tokens.weight', 'lm_head.weight')})
        audit = read(ROOT/f'runs/research/qlora_baseline_v1/{key}__siglip2__R6__qlora_v1/DET/trainability_audit.json')
        lora = sum(audit['trainable'].values())
        routed_lora = sum(value for name, value in audit['trainable'].items() if '.experts.' in name)
        ordinary_lora = lora - routed_lora
        require_equal(lora, audit['parameter_groups']['llm_lora'], key+' LoRA groups')
        lora_active = ordinary_lora + fraction(routed_lora, top_k, experts)
        width = 256
        # Q/K/V/O, two biased FFN matrices, two affine LayerNorms.
        block = 12 * width**2 + 9 * width
        bank = layers * (2 * hidden * width + 4 * block)
        masks = layers * 4 * 2
        added_ffn = layers * 8 * expert_size
        router_delta = layers * hidden * 8
        router_lora = layers * 16 * (hidden + experts + 8)
        base_row = dict(key=key, label=label, repo=repo, revision=revision, hidden_size=hidden,
            moe_layers=layers, old_experts_per_layer=experts, top_k=top_k,
            ffn_intermediate_size=intermediate, parameters_per_native_expert=expert_size,
            base_parameters=base, base_active_parameters=active,
            base_active_without_embedding_or_head=active-embedding_parameters,
            unique_embedding_and_head_parameters=embedding_parameters,
            raw_safetensors_elements=raw_total, excluded_or_aliased_elements=count(excluded),
            routed_parameters=count(routed), language_lora=lora, routed_lora=routed_lora,
            ordinary_lora=ordinary_lora, language_lora_active=lora_active,
            fixed_four_block_bank=bank, fixed_four_block_masks=masks,
            eight_new_ffn=added_ffn, router_R4_net_increase=router_delta,
            router_R5_lora=router_lora, headers=receipt)
        bases.append(base_row)
        for method in ('R1','R2','R3','R4','R5','R6'):
            trainable = 0
            addition = 0
            active_min = active_max = active
            if method in ('R1','R3'):
                branch = bank + (masks if method == 'R3' else 0)
                addition = lora + branch
                trainable = addition
                active_min = active_max = active + lora_active + branch
                for vision in ('siglip2','qwen25'):
                    observed = read(ROOT/f'runs/research/fixed_capacity_eval_v5/{key}__{vision}__fixed4__{method}__P2__SFT/trainable_parameters.json')
                    require_equal(sum(observed.values()), trainable, key+'/'+vision+'/'+method+' trainable census')
                    require_equal(sum(v for n,v in observed.items() if 'lora_' in n), lora, method+' language LoRA')
            elif method == 'R2':
                trainable = base
            elif method in ('R4','R5'):
                delta = router_delta if method == 'R4' else router_lora
                addition = lora + added_ffn + delta
                trainable_router = layers * hidden * (experts+8) if method == 'R4' else router_lora
                trainable = lora + added_ffn + trainable_router
                # Native k is unchanged: new FFNs replace old FFN slots. Only
                # OLD experts carry language LoRA, so active adapter count varies.
                active_min = active + delta + ordinary_lora
                active_max = active_min + fraction(routed_lora, top_k, experts)
                groups = read(ROOT/f'runs/research/common_pool_v1/{key}__qwen25__{method}__common8_v1/DET/trainability_audit.json')['parameter_groups']
                require_equal(groups, dict(new_experts=added_ffn, router=trainable_router, llm_lora=lora), key+'/'+method+' groups')
            else:
                addition = trainable = lora
                active_min = active_max = active + lora_active
            rows.append(dict(model_key=key, model=label, method=method,
                language_parameters=base+addition, net_added_parameters=addition,
                trainable_SFT_parameters=trainable, active_language_min=active_min,
                active_language_max=active_max,
                # The current implementation still evaluates shared Down/Up
                # for text-only batches; only the four T blocks are skipped.
                text_only_active_min=active+lora_active+layers*2*hidden*width if method in ('R1','R3') else active_min,
                text_only_active_max=active+lora_active+layers*2*hidden*width if method in ('R1','R3') else active_max))
    sigrepo = 'google/siglip2-so400m-patch14-384'
    sigdir = hub/('models--'+sigrepo.replace('/', '--'))/'snapshots'/inventory[sigrepo]['sha']
    sig, _ = headers(sigdir)
    sig = {name: shape for name, shape in sig.items() if name.startswith('vision_model.')}
    qdir = ROOT/'models/research-vision-derived'/('qwen25vision-'+inventory['Qwen/Qwen2.5-VL-7B-Instruct']['sha'])
    qwen, _ = headers(qdir)
    if any(not name.startswith(('visual.', 'model.visual.')) for name in qwen):
        raise ValueError('Donor includes non-vision tensors')
    visions = {'siglip2':dict(parameters=count(sig), feature_dim=1152),
               'qwen25':dict(parameters=count(qwen), feature_dim=3584)}
    for base in bases:
        for vision, value in visions.items():
            hidden = base['hidden_size']
            projector = hidden * (value['feature_dim']+hidden) + 2*hidden
            initial = read(ROOT/f"research_results/budget18_parameter_updates_v1/{base['key']}__{vision}__1b__SFT__budget18_s42/initial_tensors.json")
            require_equal(sum(math.prod(item['shape']) for name,item in initial['source_tensors'].items()
                if name.startswith('projector.')), projector, base['key']+'/'+vision+' MLP census')
            base['projector_'+vision] = projector
            full_initial = read(ROOT/f"research_results/budget18_parameter_updates_v1/{base['key']}__{vision}__4f__SFT__budget18_s42/initial_tensors.json")
            require_equal(sum(math.prod(item['shape']) for name,item in full_initial['source_tensors'].items()
                if name.startswith('projector.')), projector, base['key']+'/'+vision+' BF16-aligned MLP census')
            quant_hashes = {name:item['sha256'] for name,item in initial['source_tensors'].items() if name.startswith('projector.')}
            full_hashes = {name:item['sha256'] for name,item in full_initial['source_tensors'].items() if name.startswith('projector.')}
            base.setdefault('projector_alignment_profiles', {})[vision] = dict(
                QLoRA_methods_NF4_A0=quant_hashes, R2_BF16_A0=full_hashes,
                identical_weights=quant_hashes==full_hashes)
        for row in rows:
            if row['model_key'] == base['key']:
                row['full_VLM_parameters'] = {vision:row['language_parameters']+value['parameters']+base['projector_'+vision]
                    for vision,value in visions.items() if vision == 'qwen25' or row['method'] not in ('R4','R5')}
    return dict(schema_version=1, unit_B=10**9,
        active_definition='All non-routed language parameters once (unique tied embedding/head included), plus native k FFNs per MoE layer; LoRA unmerged; no vision/MLP per-token cost.',
        active_R4_R5='Theoretical range over 0..k selected OLD experts per layer; new FFNs have no LoRA. Not a measured routing average.',
        active_R1_R3='Visual token or text query after first image: fixed-bank parameters all counted. Text-only requests receive exactly zero added output, skip T blocks, but the implementation still executes shared Down/Up.',
        source_verification='Header geometry checked against materialized full-train census; additions against actual R1/R3 and R4/R5 trainability audits; projector shapes against pre-SFT census.',
        bases=bases, visions=visions, rows=rows)


def b(value):
    return f'{value/10**9:.6f}'


def tables(report):
    lines = ['### Исходные языковые базы', '',
        '| База | H / FFN width | MoE-слоёв | E / k | Всего, B | Активных, B | Активных без embedding/head, B |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for base in report['bases']:
        lines.append(f"| {base['label']} | {base['hidden_size']} / {base['ffn_intermediate_size']} | {base['moe_layers']} | {base['old_experts_per_layer']} / {base['top_k']} | {b(base['base_parameters'])} | {b(base['base_active_parameters'])} | {b(base['base_active_without_embedding_or_head'])} |")
    lines += ['', '### Добавленные компоненты: точное число параметров', '',
        '| База | 4 блока + H↔256, R1 | Gates дополнительно, R3 | 8 FFN, R4/R5 | Router: чистый прирост R4 | Router LoRA R5 | Языковые LoRA |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for base in report['bases']:
        fields=['fixed_four_block_bank','fixed_four_block_masks','eight_new_ffn','router_R4_net_increase','router_R5_lora','language_lora']
        lines.append('| '+base['label']+' | '+' | '.join(f'{base[k]:,}'.replace(',', ' ') for k in fields)+' |')
    lines += ['', '### Размер языковой части после каждого метода', '',
        'Vision encoder и alignment MLP здесь исключены. LoRA учитывается отдельными, несвёрнутыми матрицами. Активность R1/R3 дана для визуального запроса; диапазон R4/R5 — теоретические границы, не наблюдаемое среднее.', '',
        '| База | Метод | Всего, B | Прирост к исходной LLM, B | Активных на токен, B | Обучаемых на SFT/DET, B |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for row in report['rows']:
        active=b(row['active_language_min'])
        if row['active_language_min'] != row['active_language_max']:
            active+='–'+b(row['active_language_max'])
        lines.append(f"| {row['model']} | {row['method']} | {b(row['language_parameters'])} | {b(row['net_added_parameters'])} | {active} | {b(row['trainable_SFT_parameters'])} |")
    lines += ['', '### Полная VLM: LLM + frozen vision encoder + frozen MLP', '',
        f"SigLIP2 vision-only: **{report['visions']['siglip2']['parameters']:,}** параметров; Qwen vision+merger: **{report['visions']['qwen25']['parameters']:,}** параметров. Текстовая часть донора исключена.".replace(',', ' '), '',
        '| База | Метод | Всего с SigLIP2, B | Всего с Qwen encoder, B |',
        '| --- | --- | ---: | ---: |']
    for row in report['rows']:
        values=row['full_VLM_parameters']
        lines.append(f"| {row['model']} | {row['method']} | {b(values['siglip2']) if 'siglip2' in values else '—'} | {b(values['qwen25'])} |")
    lines += ['', '«—»: R4/R5 с SigLIP2 не входили в выполненную матрицу.', '',
        '| База | MLP для SigLIP2 | MLP для Qwen |', '| --- | ---: | ---: |']
    for base in report['bases']:
        lines.append(f"| {base['label']} | {base['projector_siglip2']:,} | {base['projector_qwen25']:,} |".replace(',', ' '))
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Verify existing JSON/Markdown without writes')
    args=parser.parse_args()
    report=census()
    path=ROOT/'RESEARCH_PARAMETER_COUNTS.json'
    document=ROOT/'RESEARCH_METHODS.md'
    original=document.read_text()
    if original.count(BEGIN)!=1 or original.count(END)!=1:
        raise ValueError('Exactly one generated table region required')
    prefix, rest=original.split(BEGIN)
    _, suffix=rest.split(END)
    revised=prefix+BEGIN+'\n\n'+tables(report)+'\n\n'+END+suffix
    if args.check:
        require_equal(read(path),report,'stored parameter report')
        require_equal(original,revised,'generated Markdown tables')
    else:
        path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        document.write_text(revised)
    print(json.dumps(dict(status='verified' if args.check else 'written',language_variants=len(report['rows']),full_VLM_configurations=sum(len(r['full_VLM_parameters']) for r in report['rows']),GPU_used=False)))


if __name__=='__main__':
    main()
