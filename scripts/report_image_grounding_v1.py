#!/usr/bin/env python3
"""Paired, image-cluster bootstrap and Russian report from real saved answers."""
from __future__ import annotations
import argparse,collections,csv,json,os,re,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['CUDA_VISIBLE_DEVICES']=''
from scripts.prepare_image_grounding_v1 import BASE,DATASETS,METHODS,read,rows,sha,atomic
REPORT=ROOT/'research_results/IMAGE_GROUNDING_RESULTS.md'

def paired_effect(correct,control,clusters,*,weights=None,repetitions=20000,seed=20261130):
    import numpy as np
    a=np.asarray(correct,float);b=np.asarray(control,float)
    assert a.shape==b.shape==(len(clusters),)
    w=np.ones(len(a)) if weights is None else np.asarray(weights,float)
    assert w.shape==a.shape and w.sum()>0
    labels={value:i for i,value in enumerate(dict.fromkeys(clusters))}
    indices=np.array([labels[value] for value in clusters])
    numerator=np.bincount(indices,weights=(a-b)*w,minlength=len(labels))
    denominator=np.bincount(indices,weights=w,minlength=len(labels))
    rng=np.random.default_rng(seed);replicates=[]
    for offset in range(0,repetitions,256):
        sample=rng.integers(0,len(labels),size=(min(256,repetitions-offset),len(labels)))
        den=denominator[sample].sum(1);num=numerator[sample].sum(1)
        replicates.extend((100*num[den>0]/den[den>0]).tolist())
    lo,hi=np.quantile(replicates,[.025,.975])
    return dict(difference_pp=float(100*((a-b)*w).sum()/w.sum()),ci95_low=float(lo),ci95_high=float(hi),
        bootstrap_repetitions=repetitions,valid_repetitions=len(replicates),image_clusters=len(labels))

def frame_rule(question):
    """No image, annotations, or gold query classes are read by this rule."""
    if question.startswith('Detect every object from these categories:'):label='person'
    else:
        match=re.match(r'^Locate (?:every|the (?:leftmost|rightmost|topmost|bottommost)) (.+?) in the image\.',question)
        if not match:raise ValueError('Unknown detection question for frame-only rule')
        label=match.group(1)
    return json.dumps([dict(bbox_2d=[0,0,1000,1000],label=label)],separators=(',',':'))

def detection_diagnostics(records,answers):
    from src.eval.research_detection_v1 import parse_prediction,iou
    counts=collections.Counter()
    details=[]
    for r,a in zip(records,answers,strict=True):
        score=a['detection_score'];values,error=parse_prediction(a['prediction']);targets=r['record']['detection']['objects']
        if error:
            try:
                json.loads(a['prediction'])
                kind='invalid_coordinate_range_or_order' if error in ('Four integer coordinates in0..1000 required','Ordered positive-area xyxy required') else 'invalid_schema'
            except (ValueError,TypeError):kind='invalid_JSON_syntax'
        elif not targets:kind='correct_empty_negative' if not values else 'nonempty_negative'
        elif not values:kind='empty_on_positive'
        else:
            correct_class=[p for p in values if any(p['label'].strip().casefold()==t['label'].strip().casefold() for t in targets)]
            if not correct_class:kind='wrong_class_no_target_label'
            elif score['iou50']['tp']==0:kind='correct_class_wrong_coordinates'
            elif score['iou50']['f1']<1:kind='partial_match_or_extra_objects'
            else:kind='exact_detection_match'
        counts[kind]+=1
        if error is None and any(p['bbox_2d']==[0,0,1000,1000] for p in values):counts['queries_with_exact_full_frame_box']+=1
        details.append(dict(index=r['index'],error_category=kind,format_error=error,
            best_same_class_IoU=max([iou(p['bbox_2d'],t['bbox_2d']) for p in values for t in targets if p['label'].strip().casefold()==t['label'].strip().casefold()] or [0.]),
            true_positive_boxes=score['iou50']['tp']))
    return dict(counts=counts,per_record=details)

def fmt(value):return f'{float(value):.2f}'
def interval(effect):return f"{fmt(effect['difference_pp'])} [{fmt(effect['ci95_low'])}; {fmt(effect['ci95_high'])}]"
def link(method,name,condition):return f'image_grounding_v1/models/{method}/{name}/{condition}/predictions_sorted.jsonl'
def inline_code(value):
    value=str(value).replace('\n',' ')
    delimiter='`'*(max([len(run) for run in re.findall(r'`+',value)] or [0])+1)
    return delimiter+' '+value+' '+delimiter

def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--allow-partial',action='store_true');args=parser.parse_args()
    protocol=read(BASE/'protocol.json');protocol_sha=sha(BASE/'protocol.json')
    historical=read(BASE/'historical_artifact_hashes.json')
    for path,expected in historical.items():
        if sha(path)!=expected:raise ValueError('Historical evaluation artifact changed: '+path)
    atomic(BASE/'historical_preservation_check.json',dict(status='passed',checked_artifacts=len(historical),changed_artifacts=0))
    methods=[m for m in ('R2','R5','R6') if any(j['method']==m for j in protocol['models'])]
    samples={};permutations={}
    for name,spec in protocol['datasets'].items():
        assert sha(BASE/spec['records'])==spec['records_sha256']
        assert sha(BASE/spec['permutation'])==spec['permutation_sha256']
        samples[name]=read(BASE/spec['records'])['records']
        permutations[name]=read(BASE/spec['permutation'])['rows']
        assert len(samples[name])==len(permutations[name])==spec['count']
        assert sorted(p['target_ordinal'] for p in permutations[name])==list(range(spec['count']))
    answers={};missing=[];summaries=[];effects=[];switches=[];diagnostics={};input_proofs=collections.Counter()
    for method in methods:
        loading=read(BASE/'models'/method/'model_loading.json') if (BASE/'models'/method/'model_loading.json').exists() else None
        job=next(j for j in protocol['models'] if j['method']==method)
        if sha(ROOT/job['run']/'resolved_config.json')!=job['config_sha256']:raise ValueError('Original final model configuration changed')
        if loading:
            if loading['checkpoint_sha256']!=job['checkpoint_sha256']:raise ValueError('Loading SHA differs')
            assert loading['learned_tensors_exactly_restored']>0 and loading['training_weights_changed'] is False
        for name in DATASETS:
            records=samples[name];clusters=[r['image']['rgb_sha256'] for r in records]
            for condition in protocol['conditions']:
                directory=BASE/'models'/method/name/condition
                if not (directory/'summary.json').exists():missing.append(f'{method}/{name}/{condition}');continue
                assert loading is not None
                summary=read(directory/'summary.json');values=rows(directory/'predictions_sorted.jsonl')
                assert summary['status']=='completed' and summary['records']==len(values)==len(records)
                assert summary['predictions_sha256']==sha(directory/'predictions.jsonl')
                assert read(directory/'protocol.json')['protocol_sha256']==protocol_sha
                for r,a in zip(records,values,strict=True):
                    assert r['index']==a['index'] and r['text_sha256']==a['text_sha256']
                    assert (a['method'],a['dataset'],a['condition'],a['ordinal'])==(method,name,condition,r['ordinal'])
                    assert a['source_image_id']==r['source_image_id'] and a['source_rgb_sha256']==r['image']['rgb_sha256']
                    expected=records[permutations[name][r['ordinal']]['target_ordinal']] if condition=='shuffled' else r
                    assert a['input_rgb_sha256']==(None if condition=='text_only' else expected['image']['rgb_sha256'])
                    assert a['substituted_image_id']==(None if condition=='text_only' else expected['source_image_id'])
                    assert a['input_visual_tokens']==(0 if condition=='text_only' else expected['image']['visual_tokens'])
                    assert a['original_visual_tokens']==r['image']['visual_tokens']
                    input_proofs['rows_matching_frozen_image_assignment']+=1
                    if summary['correct_reused']:
                        assert condition=='correct' and a['correct_source']=='verified_previous_public_GPU_journal'
                        input_proofs['reused_correct_rows_with_GPU_replay']+=1
                    else:
                        assert a['protocol_sha256']==sha(directory/'protocol.json')
                        audit=a['actual_input_audit'];assert audit['device'].startswith('cuda:')
                        assert audit['input_shape'][1]==a['prefill_tokens']
                        assert all(length==a['prefill_tokens'] for length in audit['valid_lengths'])
                        input_proofs['fresh_rows_with_actual_CUDA_input_audit']+=1
                    if condition=='shuffled':assert r['image']['rgb_sha256']!=a['input_rgb_sha256']
                    if condition=='text_only':
                        assert a['input_visual_tokens']==0 and a['input_rgb_sha256'] is None
                        assert a['actual_input_audit']['text_only_embeddings_exact']
                        input_proofs['true_text_only_rows']+=1
                answers[method,name,condition]=values
                row=dict(method=method,dataset=name,condition=condition,records=len(records),image_clusters=len(set(clusters)),
                    generation_origin='verified_previous_public_GPU_answers' if summary['correct_reused'] else 'fresh_GPU_answers')
                if name!='detection_test64':
                    # Recompute extraction from decoded answers, without trusting stored score fields.
                    from src.eval.vlm_benchmark_runtime_v1 import check_harness
                    check_harness()
                    from vlmeval.dataset.utils.multiple_choice import extract_answer_from_item
                    for record,value in zip(records,values,strict=True):
                        choice=extract_answer_from_item(None,dict(question=record['question'],prediction=value['prediction'],**record['options']),dataset_name=name)['opt']
                        assert value['choice']==choice and value['score']==int(choice==record['answer'])
                    counts=collections.Counter(v['choice'] for v in values)
                    row.update(accuracy_percent=100*sum(v['score'] for v in values)/len(values),
                        valid_choice_percent=100*sum(v['choice_valid'] for v in values)/len(values),
                        **{f'choice_{letter}_count':counts[letter] for letter in ('A','B','C','D','Z')})
                    assert abs(row['accuracy_percent']-summary['metrics']['accuracy_percent'])<1e-9
                else:
                    from src.eval.research_detection_v1 import score_record,aggregate
                    rescored=[score_record(r['record'],a['prediction']) for r,a in zip(records,values,strict=True)]
                    for a,value in zip(values,rescored,strict=True):assert a['detection_score']==value
                    metrics=aggregate(rescored);assert metrics==summary['metrics']
                    row.update(positive_macro_F1_IoU50=metrics['primary_score'],JSON_valid_percent=metrics['JSON_and_coordinate_valid_rate'],
                        negative_correct=sum(v['negative_correct'] for v in rescored),negative_queries=metrics['negative_queries'])
                    diagnostics[f'{method}/{condition}']=detection_diagnostics(records,values)
                summaries.append(row)
            if (method,name,'correct') not in answers:continue
            correct=answers[method,name,'correct']
            for condition in ('shuffled','text_only'):
                if (method,name,condition) not in answers:continue
                for baseline,control in zip(correct,answers[method,name,condition],strict=True):
                    assert control['prefill_tokens']-baseline['prefill_tokens']==control['prefill_token_difference'],'Recorded prefill difference is not the actual difference'
            positive=[int(bool(r['record']['detection']['objects'])) for r in records] if name=='detection_test64' else None
            def values(items):return [v['detection_score']['iou50']['f1'] for v in items] if positive is not None else [v['score'] for v in items]
            for condition in ('shuffled','text_only'):
                if (method,name,condition) not in answers:continue
                control=answers[method,name,condition]
                effect=paired_effect(values(correct),values(control),clusters,weights=positive)
                effects.append(dict(method=method,dataset=name,comparison='correct_minus_'+condition,**effect))
                if name!='detection_test64':
                    switches.append(dict(method=method,dataset=name,control=condition,
                        changed_choice_count=sum(a['choice']!=b['choice'] for a,b in zip(correct,control)),
                        changed_choice_percent=100*sum(a['choice']!=b['choice'] for a,b in zip(correct,control))/len(correct),
                        raw_text_changed_count=sum(a['prediction']!=b['prediction'] for a,b in zip(correct,control)),
                        correct_to_wrong=sum(a['score']==1 and b['score']==0 for a,b in zip(correct,control)),
                        wrong_to_correct=sum(a['score']==0 and b['score']==1 for a,b in zip(correct,control))))
    if missing and not args.allow_partial:raise ValueError('Inference incomplete: '+str(missing))
    atomic(BASE/'input_integrity_validation.json',dict(status='passed' if not missing else 'partial',
        protocol_sha256=protocol_sha,counts=dict(input_proofs),
        frozen_data_and_permutation_SHA_verified=True,shared_assignment_verified_for_all_completed_rows=True))
    preflight=[]
    for method in methods:
        log=ROOT/'logs/research/image_grounding_v1'/f'{method}_probe.log'
        if not log.exists():continue
        examples=[]
        for line in log.read_text().splitlines():
            try:value=json.loads(line)
            except (ValueError,TypeError):continue
            if isinstance(value,dict) and value.get('event')=='grounding_probe':examples.append(value)
        combinations={(v['dataset'],v['condition']) for v in examples}
        if not missing:assert len(combinations)==9 and all(len({v['index'] for v in examples if (v['dataset'],v['condition'])==key})>=2 for key in combinations)
        preflight.append(dict(method=method,log_sha256=sha(log),examples=examples))
    if not missing:assert len(preflight)==len(methods)
    atomic(BASE/'preflight_examples.json',dict(status='completed' if not missing else 'partial',models=preflight))
    did=None;comparisons={}
    name='RealWorldQA'
    if all((m,name,c) in answers for m in ('R5','R6') for c in ('correct','shuffled')):
        import numpy as np
        clusters=[r['image']['rgb_sha256'] for r in samples[name]]
        score=lambda m,c:np.array([r['score'] for r in answers[m,name,c]])
        did=paired_effect(score('R5','correct')-score('R5','shuffled'),score('R6','correct')-score('R6','shuffled'),clusters)
        for c in ('correct','shuffled','text_only'):
            if all((m,name,c) in answers for m in ('R5','R6')):comparisons[c]=paired_effect(score('R5',c),score('R6',c),clusters)
    rule=None
    if 'detection_test64' in samples:
        from src.eval.research_detection_v1 import score_record,aggregate
        rule_answers=[dict(index=r['index'],prediction=frame_rule(r['question'])) for r in samples['detection_test64']]
        for record,value in zip(samples['detection_test64'],rule_answers,strict=True):value['detection_score']=score_record(record['record'],value['prediction'])
        rule=aggregate([v['detection_score'] for v in rule_answers])
        atomic(BASE/'detection_full_frame_rule.json',dict(description='Image-free one full-frame box; label parsed only from question; all80 => person',metrics=rule,predictions=rule_answers))
        records=samples['detection_test64'];clusters=[r['image']['rgb_sha256'] for r in records]
        positive=[int(bool(r['record']['detection']['objects'])) for r in records]
        for method in methods:
            if (method,'detection_test64','correct') in answers:
                effect=paired_effect([v['detection_score']['iou50']['f1'] for v in answers[method,'detection_test64','correct']],
                    [v['detection_score']['iou50']['f1'] for v in rule_answers],clusters,weights=positive)
                effects.append(dict(method=method,dataset='detection_test64',comparison='correct_minus_full_frame_rule',**effect))
    def save_csv(name,records):
        fields=list(dict.fromkeys(k for row in records for k in row))
        target=BASE/name;temporary=target.with_name(target.name+f'.{os.getpid()}.tmp')
        with temporary.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(records)
        temporary.replace(target)
    save_csv('summary.csv',summaries);save_csv('paired_effects.csv',effects);save_csv('answer_changes.csv',switches)
    baselines=[]
    for name in ('RealWorldQA','MMStar'):
        records=samples[name]
        baselines.append(dict(rule='constant_B',dataset=name,records=len(records),
            correct_count=sum(r['answer']=='B' for r in records),accuracy_percent=100*sum(r['answer']=='B' for r in records)/len(records)))
    if rule:baselines.append(dict(rule='full_frame',dataset='detection_test64',records=64,
        positive_macro_F1_IoU50=rule['primary_score'],JSON_valid_percent=rule['JSON_and_coordinate_valid_rate'],negative_correct=0,negative_queries=8))
    save_csv('baselines.csv',baselines)
    model_comparisons=[dict(dataset='RealWorldQA',comparison='R5_minus_R6_'+condition,**value) for condition,value in comparisons.items()]
    if did:model_comparisons.append(dict(dataset='RealWorldQA',comparison='R5_minus_R6_grounding_gain',**did))
    save_csv('R5_R6_comparison.csv',model_comparisons)
    # The published tables are formatted from the saved CSV, then checked against recomputed answers.
    with (BASE/'summary.csv').open() as f:saved=list(csv.DictReader(f))
    with (BASE/'paired_effects.csv').open() as f:saved_effects=list(csv.DictReader(f))
    for a,b in zip(summaries,saved,strict=True):
        for key,value in a.items():assert b[key]==str(value)
    table={(r['method'],r['dataset'],r['condition']):r for r in saved}
    effect_table={(r['method'],r['dataset'],r['comparison']):r for r in saved_effects}
    atomic(BASE/'analysis.json',dict(status='completed' if not missing else 'partial',protocol_sha256=protocol_sha,
        summaries=summaries,effects=effects,answer_changes=switches,R5_minus_R6_grounding_gain_RealWorldQA=did,
        R5_minus_R6_accuracy_RealWorldQA=comparisons,missing=missing,unavailable=protocol['unavailable'],
        detection_diagnostics=diagnostics,bootstrap=protocol['bootstrap'],analysis_source_sha256=sha(Path(__file__))))
    lines=[]
    conclusions=[]
    for name in DATASETS:
        for method in methods:
            e=effect_table.get((method,name,'correct_minus_shuffled'))
            if not e:continue
            lo,hi=float(e['ci95_low']),float(e['ci95_high'])
            status='положительный эффект подтверждается парным интервалом' if lo>0 else 'правильная картинка ухудшает score по парному интервалу' if hi<0 else 'интервал включает ноль; данных недостаточно для вывода о направлении эффекта'
            conclusions.append(f"**{method}, {name}: {interval(e)} п.п.** — {status}.")
    beneficial=[f"{r['method']}/{r['dataset']}" for r in effects if r['comparison']=='correct_minus_shuffled' and r['ci95_low']>0]
    harmful=[f"{r['method']}/{r['dataset']}" for r in effects if r['comparison']=='correct_minus_shuffled' and r['ci95_high']<0]
    uncertain=[f"{r['method']}/{r['dataset']}" for r in effects if r['comparison']=='correct_minus_shuffled' and r['ci95_low']<=0<=r['ci95_high']]
    if conclusions:
        opening='**Прямой ответ.** '
        opening+=('Правильная картинка повышает score относительно чужой для '+', '.join(beneficial)+'. ') if beneficial else 'Ни одна завершённая пара модель/задача не показала положительный эффект правильной картинки с 95%-м парным интервалом целиком выше нуля. '
        if harmful:opening+='Отрицательный эффект обнаружен для '+', '.join(harmful)+'. '
        if uncertain:opening+='Для '+', '.join(uncertain)+' интервал включает ноль: данных недостаточно для вывода о направлении эффекта. '
        lines+=[opening,'',*['- '+s for s in conclusions],'']
    else:lines+=['**Расчёт продолжается:** завершённых парных условий пока недостаточно для вывода о пользе правильной картинки.','']
    if did:lines += [f"Основная проверка R5 против R6 на RealWorldQA: разность выигрышей от правильной картинки **{interval(did)} п.п.**. Интервал {'включает' if did['ci95_low']<=0<=did['ci95_high'] else 'не включает'} ноль.",'']
    r2_text=effect_table.get(('R2','RealWorldQA','correct_minus_text_only'))
    if r2_text and float(r2_text['ci95_high'])<0:
        lines += [f"Отдельный результат: для **R2/RealWorldQA correct − text_only = {interval(r2_text)} п.п.** Подача изображения вместе с визуальными токенами снижает accuracy относительно настоящего текстового входа. Это не эффект соответствия изображения вопросу: его выделяет основной контроль correct − shuffled; text_only также меняет длину и позиции контекста.",'']
        valid=[fmt(table['R2','RealWorldQA',c]['valid_choice_percent']) for c in protocol['conditions']]
        lines += [f"Для R2/RealWorldQA доля ответов с извлечённым допустимым вариантом: correct **{valid[0]}%**, shuffled **{valid[1]}%**, text_only **{valid[2]}%**. Поэтому падение accuracy при визуальном входе включает нарушение выдачи допустимого ответа; его нельзя трактовать только как ошибку понимания изображения.",'']
    if missing:lines += ['**Неполная матрица:** '+', '.join(missing), '']
    lines += ['# Зависимость ответов от соответствия изображения вопросу','',
        'Использованы три финальных чекпойнта GigaChat3.1 + Qwen2.5-VL encoder: R2 (full fine-tuning), R5 (QLoRA +8 FFN и router LoRA), R6 (QLoRA без новых экспертов). Нового обучения нет. Исходная LLM: 10.672534 B параметров всего и 1.825174 B активных на токен; размеры добавлений описаны в [методах](../RESEARCH_METHODS.md).',
        'Все выводы относятся к этим трём конфигурациям, одному training seed42, указанным данным и бюджету декодирования. Интервалы отражают вариативность тестовых изображений при фиксированных обученных весах; они не оценивают вариативность повторного обучения.','',
        f"В завершённых условиях сохранено {sum(r['records'] for r in summaries)} ответов: {sum(r['records'] for r in summaries if r['generation_origin']=='verified_previous_public_GPU_answers')} переиспользованы после GPU-проверок, остальные получены заново на GPU. Полная запланированная матрица содержит 27 условий и 20 961 ответ.",'',
        '## Полные MCQ-наборы: абсолютные оценки и парные разности','',
        '| Набор | Метод | correct, % | shuffled, % | text_only, % | correct − shuffled, п.п. [95% CI] | correct − text_only, п.п. [95% CI] |',
        '| --- | --- | ---: | ---: | ---: | --- | --- |']
    for name in ('RealWorldQA','MMStar'):
        for method in methods:
            if not all((method,name,c) in table for c in protocol['conditions']):continue
            scores=[fmt(table[method,name,c]['accuracy_percent']) for c in protocol['conditions']]
            e=[interval(effect_table[method,name,'correct_minus_'+c]) for c in ('shuffled','text_only')]
            lines.append('| '+' | '.join([name,method,*scores,*e])+' |')
    lines+=['','Разности и интервалы рассчитаны по неокруглённым оценкам отдельных примеров; они могут отличаться от вычитания округлённых процентов в таблице.',
        'В correct сохранены исходные ответы только после проверки SHA финальных весов, протокола, всех ID/вопросов/options/эталонов, полного scorer table и контрольного воспроизведения трёх исходных GPU-батчей на каждом публичном наборе. Результаты этой проверки: `models/METHOD/DATASET/correct/correct_replay_verification.json`. При несовпадении runner автоматически генерирует correct заново; в summary записано, использовался ли прежний journal.','',
        '## R5 против R6 на RealWorldQA','']
    for condition,comparison in comparisons.items():lines.append(f'- R5 − R6 в условии `{condition}`: **{interval(comparison)} п.п.**')
    if 'shuffled' in comparisons:
        margin=comparisons['shuffled']
        wording='сохраняет более высокий score' if margin['difference_pp']>0 else 'имеет более низкий score' if margin['difference_pp']<0 else 'имеет тот же score'
        evidence='Парный интервал включает ноль, поэтому убедительного преимущества по этой разности не установлено.' if margin['ci95_low']<=0<=margin['ci95_high'] else 'Парный интервал этой разности не включает ноль.'
        lines+=['',f"После замены правильных изображений чужими R5 по точечной оценке **{wording}**, чем R6; разность {interval(margin)} п.п. {evidence}",'']
    if did:lines += [f'- Разность разностей: **{interval(did)} п.п.** — `[R5(correct)−R5(shuffled)]−[R6(correct)−R6(shuffled)]`.','']
    lines+=['## Смена ответа, переходы и смещение к буквам','',
        'Смена ответа — изменение извлечённого штатным scorer варианта A/B/C/D или состояния Z (не удалось извлечь вариант); изменения одного лишь текста записаны отдельно в CSV. Невалидные ответы считаются неправильными. Все частоты ниже имеют знаменателем весь набор.','',
        '| Набор | Метод | Контроль | Смена варианта, % | Верно → неверно | Неверно → верно |',
        '| --- | --- | --- | ---: | ---: | ---: |']
    for r in switches:lines.append(f"| {r['dataset']} | {r['method']} | {r['control']} | {fmt(r['changed_choice_percent'])} | {r['correct_to_wrong']} | {r['wrong_to_correct']} |")
    lines+=['','| Набор | Метод | Условие | Допустимый вариант, % | A | B | C | D | Z |','| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in saved:
        if r['dataset']=='detection_test64':continue
        lines.append('| '+' | '.join([r['dataset'],r['method'],r['condition'],fmt(r['valid_choice_percent']),*[r['choice_'+c+'_count'] for c in 'ABCDZ']])+' |')
    for name in ('RealWorldQA','MMStar'):
        r=samples[name];counter=collections.Counter(v['answer'] for v in r)
        lines += ['',f"Постоянный ответ **B** на {name}: **{sum(v['answer']=='B' for v in r)}/{len(r)} = {fmt(100*sum(v['answer']=='B' for v in r)/len(r))}%**. Эталоны: {dict(sorted(counter.items()))}."]
        baseline=100*sum(v['answer']=='B' for v in r)/len(r)
        margins=[f"{method}: {float(table[method,name,'correct']['accuracy_percent'])-baseline:+.2f} п.п." for method in methods if (method,name,'correct') in table]
        if margins:lines.append('Разница correct с постоянным B по точечным оценкам: '+', '.join(margins)+ ' Этот разрыв включает пользу текста вопроса и сам по себе не выделяет пользу соответствующего изображения.')
    lines+=['','**Чувствительность и польза различаются:** высокая доля сменившихся ответов показывает, что изображение влияет на модель. Полезное grounding подтверждается положительной разностью accuracy и преобладанием переходов «верно → неверно» после подмены, с учётом парного интервала. Само изменение ответа не доказывает, что модель лучше использует правильную картинку.','',
        '## Detection test64 и контроль одной рамкой','',
        '| Метод | Условие | Positive macro F1@IoU0.5 | JSON и координаты валидны, % | Верные пустые ответы на отрицательные запросы |',
        '| --- | --- | ---: | ---: | ---: |']
    for r in saved:
        if r['dataset']=='detection_test64':lines.append(f"| {r['method']} | {r['condition']} | {fmt(r['positive_macro_F1_IoU50'])} | {fmt(r['JSON_valid_percent'])} | {r['negative_correct']}/{r['negative_queries']} |")
    if rule:lines.append(f"| Правило без изображения | рамка [0,0,1000,1000] | {fmt(rule['primary_score'])} | {fmt(rule['JSON_and_coordinate_valid_rate'])} | 0/8 |")
    lines+=['','Правило всегда выдаёт один объект: класс разбирается из текста вопроса; для запроса всех классов используется person. Изображения и разметка не передаются правилу. Метрика — штатный positive-query macro F1 по 56 положительным запросам; отрицательные8 учитываются отдельно. Это не COCO mAP. Detection генерируется заново во всех трёх условиях native-путём, greedy, batch1, максимум256 токенов, с одним и тем же текстом и chat template.','',
        '| Метод | correct − shuffled, F1 п.п. [95% CI] | correct − text_only, F1 п.п. [95% CI] | correct − правило, F1 п.п. [95% CI] |','| --- | --- | --- | --- |']
    for method in methods:
        if all((method,'detection_test64','correct_minus_'+c) in effect_table for c in ('shuffled','text_only','full_frame_rule')):
            lines.append('| '+' | '.join([method,*[interval(effect_table[method,'detection_test64','correct_minus_'+c]) for c in ('shuffled','text_only','full_frame_rule')]])+' |')
    lines+=['','При F1 около нуля оценка зависимости качества от изображения ограничена: ошибки в обоих условиях дают нулевую разность, даже когда сами ответы меняются. Это проверка качества относительно фиксированной разметки test64; протокол и ограничения целевых объектов описаны в [DETECTION_PIPELINE.md](../DETECTION_PIPELINE.md).']
    if diagnostics.get('R2/text_only',{}).get('counts',{}).get('invalid_JSON_syntax')==len(samples['detection_test64']):
        lines+=['','У R2 в detection text_only все 64 ответа нарушают строгий JSON-формат и поэтому получают нулевой F1 штатного scorer. Положительная разность correct − text_only здесь включает этот сбой формата и не доказывает пользу соответствующего изображения; основной correct − shuffled равен нулю.']
    lines+=['','Разбор ошибок по запросам (категории взаимоисключающие; наличие рамки на весь кадр — дополнительный признак):','',
        '| Метод/условие | Невалидный JSON | Неверная схема | Невалидные координаты | Класс не совпал с эталоном | Нужный класс, неверные координаты | Пусто на положительном | Есть точная рамка на весь кадр |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for key,diagnostic in diagnostics.items():
        count=diagnostic['counts'];names=('invalid_JSON_syntax','invalid_schema','invalid_coordinate_range_or_order','wrong_class_no_target_label','correct_class_wrong_coordinates','empty_on_positive','queries_with_exact_full_frame_box')
        lines.append('| '+' | '.join([key,*[str(count.get(k,0)) for k in names]])+' |')
    lines+=['','## Протокол подмен и проверка настоящего text_only','',
        'Одна перестановка на набор, seed42, общая для R2/R5/R6. Подбираются реальные чужие изображения из того же набора: глобальное минимальное назначение по разнице числа visual tokens и геометрии; одинаковый decoded-RGB hash запрещён, включая дубликаты. Вопросы, options, их порядок, системный chat template, greedy-параметры и scorer между условиями сохраняются. Эталоны не участвуют в подборе подмен.','']
    lines+=['MCQ используют исходные prompts и scorer VLMEvalKit commit `ed3e918edf4a62e0bf42a2768655e02d45312fef`, extractor `exact_matching`, без внешнего LLM-судьи. Greedy, максимум64 новых токена, context4096, максимум8 запросов в батче с одинаковой точной длиной prefill, без padding. Версии данных, файловые SHA и исходный протокол: [PUBLIC_BENCHMARK_PROTOCOL.md](../PUBLIC_BENCHMARK_PROTOCOL.md) и [протокол этого эксперимента](image_grounding_v1/protocol.json).',
        'В исходной публичной оценке на обоих наборах зафиксировано 0 точных decoded-RGB пересечений с локальными alignment/A1/SFT/DET train images; стандартные наборы не сокращались. Эта проверка не устанавливает отсутствие пересечений с неизвестными корпусами исходного предобучения базовых моделей.','']
    for name,item in protocol['data_checks'].items():lines.append(f"- {name}: {item['records']} вопросов, {item['unique_RGB_images']} RGB-кластеров; совпадений RGB при подмене **{item['same_RGB_substitutions']}**; одинаковое число visual tokens в **{item['equal_visual_token_counts']}** парах; средняя абсолютная разница **{item['mean_abs_visual_token_difference']:.4f}** токена.")
    lines+=['','В text_only удаляется image-элемент до построения chat template; маркер и визуальные токены отсутствуют. На фактическом вызове model.generate проверены нулевое число visual tokens, длина входа и побитное равенство inputs_embeds embedding lookup текстовых token IDs. Пустая картинка не используется. В ответах сохранены actual_input_audit, text_sha256, prefill_tokens и signed prefill_token_difference. Анализатор сверяет разницу с фактическими длинами correct/control и проверяет идентичность текста между условиями.',
        'Сравнение correct − text_only также меняет присутствие и число визуальных токенов, позиции последующего текста и длину контекста. Поэтому оно не заменяет основной контроль correct − shuffled, проверяющий соответствие картинки вопросу.','',
        'Bootstrap: 20 000 парных ресемплирований, seed20261130, percentile 95% CI. Единица — исходное RGB-изображение со всеми его вопросами; при разном числе вопросов считается отношение суммы правильных ответов к числу вопросов. Для detection в знаменателе F1 остаются только положительные запросы, но ресемплируются полные image-кластеры. Для разности выигрышей R5/R6 одни и те же вопросы и кластеры используются одновременно для обеих моделей. Интервалы не скорректированы на множественные сравнения и не включают вариативность выбора другой перестановки.',
        'R2 отличается от QLoRA-методов также бюджетом SFT и BF16-alignment профилем проектора. Поэтому сравниваются сохранённые конфигурации; различия нельзя приписывать исключительно одному изменению архитектуры. Рецепты и ограничения описаны в [RESEARCH_METHODS.md](../RESEARCH_METHODS.md).','',
        '## Примеры','',
        'Ниже детерминированно выбраны первые по ordinal случаи переходов, а не ручная выборка по внешнему виду картинки. Полные decoded ответы и generated token IDs находятся по ссылкам.','']
    for name in ('RealWorldQA','MMStar'):
        for method in methods:
            if not all((method,name,c) in answers for c in protocol['conditions']):continue
            c,s,t=(answers[method,name,k] for k in protocol['conditions'])
            picks=[]
            for predicate,label in ((lambda a,b:a['score'] and not b['score'],'правильная картинка помогла'),(lambda a,b:not a['score'] and b['score'],'чужая картинка дала правильный ответ'),(lambda a,b:a['choice']==b['choice'],'ответ не изменился')):
                found=next((i for i,(a,b) in enumerate(zip(c,s)) if predicate(a,b)),None)
                if found is not None and found not in picks:
                    picks.append(found);r=samples[name][found]
                    lines.append(f"- **{name}/{method}, ID `{r['index']}`**, {label}. Эталон **{r['answer']}**; correct **{c[found]['choice']}**, shuffled **{s[found]['choice']}**, text_only **{t[found]['choice']}**. Исходное image ID `{c[found]['source_image_id']}`, чужое `{s[found]['substituted_image_id']}`. Вопрос: {r['question']} [Ответы correct]({link(method,name,'correct')}), [shuffled]({link(method,name,'shuffled')}), [text_only]({link(method,name,'text_only')}).")
    for method in methods:
        key=(method,'detection_test64','correct')
        if key not in answers:continue
        detail=diagnostics[method+'/correct']['per_record']
        found=next((i for i,d in enumerate(detail) if d['error_category'] in ('invalid_JSON_syntax','wrong_class_no_target_label','correct_class_wrong_coordinates')),None)
        if found is not None:
            record=samples['detection_test64'][found];value=answers[key][found];diagnostic=detail[found]
            snippet=inline_code(value['prediction'][:220])
            target=json.dumps(record['record']['detection']['objects'],ensure_ascii=False,separators=(',',':'))
            lines.append(f"- **Detection/{method}, ID `{record['index']}`**, image ID `{record['source_image_id']}`: `{diagnostic['error_category']}`, лучший IoU для нужного класса **{diagnostic['best_same_class_IoU']:.4f}**. Ответ: {snippet}. Эталон: `{target}`. [Все ответы]({link(method,'detection_test64','correct')}).")
    lines+=['','## Формулировки для статьи','']
    if did:
        lines.append(f"1. «Для GigaChat3.1 с энкодером Qwen2.5-VL разность эффектов правильного изображения между R5 и R6 на RealWorldQA составила {interval(did)} п.п. при парном bootstrap по изображениям. {'Интервал включает ноль, поэтому преимущество R5 в исходной accuracy нельзя уверенно связать с большей пользой от соответствующего изображения.' if did['ci95_low']<=0<=did['ci95_high'] else 'В этой паре фиксированных конфигураций эффекты соответствия изображения различаются; это не устанавливает общий эффект метода при повторном обучении.'}»")
    real_changes={r['method']:r for r in switches if r['dataset']=='RealWorldQA' and r['control']=='shuffled'}
    if all(m in real_changes for m in ('R5','R6')):
        lines.append(f"2. «На RealWorldQA замена изображения меняла извлечённый ответ в {fmt(real_changes['R5']['changed_choice_percent'])}% случаев у R5 и {fmt(real_changes['R6']['changed_choice_percent'])}% у R6. Такая чувствительность сама по себе не подтверждает полезное grounding: эффекты correct − shuffled составили {interval(effect_table['R5','RealWorldQA','correct_minus_shuffled'])} и {interval(effect_table['R6','RealWorldQA','correct_minus_shuffled'])} п.п. соответственно.»")
    else:lines.append('2. «Изменение ответа и полезный эффект соответствия изображения оценивались раздельно по парным тестовым примерам.»')
    if rule:lines.append(f"3. «На внутреннем prompted-detection test64 модели сопоставлялись с правилом без изображения, выдающим рамку на весь кадр (positive macro F1@IoU0.5 = {fmt(rule['primary_score'])}). Ненулевой F1 сам по себе не доказывает локализацию; результаты ограничены 56 положительными и 8 отрицательными запросами, тремя конфигурациями и одним seed обучения.»")
    lines+=['','## Артефакты и воспроизведение','',
        '- [Протокол](image_grounding_v1/protocol.json), [точные команды](image_grounding_v1/commands.sh), [состояние очереди](image_grounding_v1/queue_state.json).',
        '- [Первоначальные GPU-проверки до полных прогонов](image_grounding_v1/preflight_examples.json): image IDs, хеши текста, число visual tokens и decoded ответы во всех режимах.',
        '- [Итоговые абсолютные метрики CSV](image_grounding_v1/summary.csv), [парные разности и CI](image_grounding_v1/paired_effects.csv), [переходы ответов](image_grounding_v1/answer_changes.csv).',
        '- [Сравнение R5/R6 и разность выигрышей CSV](image_grounding_v1/R5_R6_comparison.csv), [контроли B и полной рамки CSV](image_grounding_v1/baselines.csv).',
        '- [Полный анализ и диагностика ошибок](image_grounding_v1/analysis.json), [правило одной рамки](image_grounding_v1/detection_full_frame_rule.json).',
        '- [Повторный аудит RGB всех изображений](image_grounding_v1/RGB_input_reaudit.json), [аудит отсутствия image-маркеров](image_grounding_v1/text_only_marker_audit.json), [неизменность прежних результатов](image_grounding_v1/historical_preservation_check.json).',
        '- [Независимая сверка фактических входов с общей картой подмен](image_grounding_v1/input_integrity_validation.json): SHA данных и перестановок, IDs/RGB, число визуальных токенов и фактические CUDA-входы.',
        '- Карты перестановок: [RealWorldQA](image_grounding_v1/permutations/RealWorldQA.json), [MMStar](image_grounding_v1/permutations/MMStar.json), [detection](image_grounding_v1/permutations/detection_test64.json).',
        '- Исходные данные с ID, RGB hashes и вопросами: `image_grounding_v1/data/`. Ответы, протоколы, SHA и проверочные примеры: `image_grounding_v1/models/METHOD/`. Сырые изображения и веса не дублируются.',
        '',f"Проверка отчёта: значения таблиц прочитаны из сохранённых CSV и сверены с повторным извлечением ответов штатным MCQ scorer и повторным detection scoring. Проверено {len(saved)} строк условий; пропуски: {len(missing)}. [Квитанция](image_grounding_v1/report_validation.json)."]
    temporary_report=REPORT.with_name(REPORT.name+f'.{os.getpid()}.tmp')
    temporary_report.write_text('\n'.join(lines)+'\n');temporary_report.replace(REPORT)
    atomic(BASE/'report_validation.json',dict(status='passed' if not missing else 'partial',checked_condition_rows=len(saved),missing=missing,
        summary_csv_sha256=sha(BASE/'summary.csv'),effects_csv_sha256=sha(BASE/'paired_effects.csv'),report_sha256=sha(REPORT),
        protocol_sha256=protocol_sha,source_answers_recomputed=True,CSV_round_trip_exact=True,actual_prefill_differences_checked=True,updated_unix=time.time()))
    from scripts.validate_image_grounding_report_v1 import verify
    verify()
    if not missing:
        import subprocess
        for profile in ('metrics','all-final'):
            subprocess.run([sys.executable,str(ROOT/'scripts/prepare_paper_export_v2.py'),'--profile',profile],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
    print(json.dumps(dict(event='grounding_report_ready',report=str(REPORT),condition_rows=len(saved),missing=missing,difference_in_differences=did),ensure_ascii=False))

if __name__=='__main__':
    import fcntl
    with (BASE/'.analysis.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        main()
