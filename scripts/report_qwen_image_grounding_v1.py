#!/usr/bin/env python3
"""Recompute the native Qwen image-control scores and a Russian CSV-backed report."""
from __future__ import annotations
import argparse, collections, csv, json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['CUDA_VISIBLE_DEVICES']=''
from scripts.prepare_image_grounding_v1 import read,rows,sha,atomic
from scripts.prepare_qwen_image_grounding_v1 import BASE
from scripts.report_image_grounding_v1 import paired_effect,interval,fmt,detection_diagnostics,frame_rule
ORIGINAL=ROOT/'research_results/image_grounding_v1'
REPORT=ROOT/'research_results/QWEN_IMAGE_GROUNDING_RESULTS.md'
CONDITIONS=('correct','shuffled','text_only')

def save_csv(name,values):
    fields=list(dict.fromkeys(k for v in values for k in v))
    path=BASE/name;temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(values)
    temp.replace(path)

def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--no-export',action='store_true',help='Recompute from the metrics-only bundle without local weights/images')
    args=parser.parse_args()
    from src.eval.vlm_benchmark_runtime_v1 import check_harness
    from src.eval.research_detection_v1 import score_record,aggregate
    check_harness()
    from vlmeval.dataset.utils.multiple_choice import extract_answer_from_item
    protocol=read(BASE/'protocol.json');protocol_sha=sha(BASE/'protocol.json')
    extension=read(BASE/'execution_extension.json')
    assert extension['original_protocol_sha256']==protocol_sha
    assert sha(ROOT/'scripts/resume_qwen_image_grounding_v1.py')==extension['extension_source_sha256']
    assert sha(BASE/'native_image_metadata.json')==extension['metadata_sha256']
    native_metadata=read(BASE/'native_image_metadata.json')
    for name,value in protocol['source_sha256'].items():assert sha(ROOT/name)==value
    assert sha(BASE/'source_manifest.json')==protocol['source_manifest_sha256']
    assert sha(ORIGINAL/'protocol.json')==protocol['original_grounding_protocol_sha256']
    old_receipt=read(ORIGINAL/'report_validation.json')
    assert sha(ORIGINAL/'paired_effects.csv')==old_receipt['effects_csv_sha256']
    assert sha(ORIGINAL/'summary.csv')==old_receipt['summary_csv_sha256']
    assert sha(ROOT/'research_results/IMAGE_GROUNDING_RESULTS.md')==old_receipt['report_sha256']
    summary=[];effects=[];changes=[];answer_sets={};samples={};diagnostics={};input_counts=collections.Counter()
    for name,spec in protocol['datasets'].items():
        assert sha(ORIGINAL/spec['records'])==spec['records_sha256']
        assert sha(ORIGINAL/spec['permutation'])==spec['permutation_sha256']
        raw_source=(ROOT/'datasets/research/detection-v1/detection_test.jsonl' if name=='detection_test64'
                    else ROOT/'datasets/benchmarks/public_v1'/(name+'.tsv'))
        frozen_data=read(ORIGINAL/spec['records'])
        assert frozen_data['source_sha256']==spec['source_sha256']
        if raw_source.exists():assert sha(raw_source)==spec['source_sha256']
        records=frozen_data['records'];samples[name]=records
        mapping=read(ORIGINAL/spec['permutation'])['rows'];clusters=[r['image']['rgb_sha256'] for r in records]
        for condition in CONDITIONS:
            directory=BASE/'models'/name/condition;s=read(directory/'summary.json');values=rows(directory/'predictions_sorted.jsonl')
            assert s['status']=='completed' and len(values)==s['records']==len(records)
            assert s['protocol_sha256']==protocol_sha and sha(directory/'predictions.jsonl')==s['predictions_sha256']
            cell_sha=sha(directory/'protocol.json');assert read(directory/'protocol.json')['protocol_sha256']==protocol_sha
            for r,a in zip(records,values,strict=True):
                assert (r['index'],r['ordinal'],r['text_sha256'])==(a['index'],a['ordinal'],a['text_sha256'])
                assert a['protocol_sha256']==cell_sha and (a['dataset'],a['condition'])==(name,condition)
                target=records[mapping[r['ordinal']]['target_ordinal']] if condition=='shuffled' else r
                assert a['source_rgb_sha256']==r['image']['rgb_sha256'] and a['source_image_id']==r['source_image_id']
                assert a['input_rgb_sha256']==(None if condition=='text_only' else target['image']['rgb_sha256'])
                expected_native=native_metadata['images'][target['image']['path']]['native_visual_tokens']
                assert a['input_visual_tokens']==(0 if condition=='text_only' else expected_native)
                assert a['original_visual_tokens']==native_metadata['images'][r['image']['path']]['native_visual_tokens']
                if 'execution_extension_sha256' in a:assert a['execution_extension_sha256']==sha(BASE/'execution_extension.json')
                assert a['actual_input_audit']['device'].startswith('cuda:')
                if condition=='shuffled':assert a['input_rgb_sha256']!=r['image']['rgb_sha256']
                if condition=='text_only':
                    audit=a['actual_input_audit'];assert audit['true_text_only_actual_inputs'] and not audit['visual_keys']
                    assert audit['image_special_token_count']==0 and not a['visual_token_counts']
                    input_counts['actual_text_only_rows_verified']+=1
                input_counts['actual_image_assignment_and_GPU_input_verified']+=1
            row=dict(model='Qwen2.5-VL-7B-Instruct_NF4',dataset=name,condition=condition,records=len(records),image_clusters=len(set(clusters)))
            if name!='detection_test64':
                for r,a in zip(records,values,strict=True):
                    choice=extract_answer_from_item(None,dict(question=r['question'],prediction=a['prediction'],**r['options']),dataset_name=name)['opt']
                    assert a['choice']==choice and a['choice_valid']==(choice in r['options']) and a['score']==int(choice==r['answer'])
                counts=collections.Counter(a['choice'] for a in values)
                row.update(accuracy_percent=100*sum(a['score'] for a in values)/len(values),
                    valid_choice_percent=100*sum(a['choice_valid'] for a in values)/len(values),
                    **{f'choice_{c}_count':counts[c] for c in 'ABCDZ'})
                assert abs(row['accuracy_percent']-s['metrics']['accuracy_percent'])<1e-9
            else:
                scores=[score_record(r['record'],a['prediction']) for r,a in zip(records,values,strict=True)]
                assert scores==[a['detection_score'] for a in values]
                metrics=aggregate(scores);assert metrics==s['metrics']
                row.update(positive_macro_F1_IoU50=metrics['primary_score'],JSON_valid_percent=metrics['JSON_and_coordinate_valid_rate'],
                    negative_correct=sum(v['negative_correct'] for v in scores),negative_queries=8)
                diagnostics[condition]=detection_diagnostics(records,values)
            summary.append(row);answer_sets[name,condition]=values
        correct=answer_sets[name,'correct']
        weights=[int(bool(r['record']['detection']['objects'])) for r in records] if name=='detection_test64' else None
        def score(values):return [a['detection_score']['iou50']['f1'] if weights is not None else a['score'] for a in values]
        for condition in ('shuffled','text_only'):
            control=answer_sets[name,condition]
            for a,b in zip(correct,control):assert b['prefill_tokens']-a['prefill_tokens']==b['prefill_token_difference']
            effect=paired_effect(score(correct),score(control),clusters,weights=weights)
            effects.append(dict(dataset=name,comparison='correct_minus_'+condition,**effect))
            if name!='detection_test64':
                changes.append(dict(dataset=name,control=condition,changed_choice_count=sum(a['choice']!=b['choice'] for a,b in zip(correct,control)),
                    changed_choice_percent=100*sum(a['choice']!=b['choice'] for a,b in zip(correct,control))/len(records),
                    raw_text_changed_count=sum(a['prediction']!=b['prediction'] for a,b in zip(correct,control)),
                    correct_to_wrong=sum(a['score']==1 and b['score']==0 for a,b in zip(correct,control)),
                    wrong_to_correct=sum(a['score']==0 and b['score']==1 for a,b in zip(correct,control)),
                    correct_to_invalid=sum(a['score']==1 and not b['choice_valid'] for a,b in zip(correct,control)),
                    correct_to_valid_wrong=sum(a['score']==1 and b['choice_valid'] and b['score']==0 for a,b in zip(correct,control)),
                    invalid_to_correct=sum(not a['choice_valid'] and b['score']==1 for a,b in zip(correct,control)),
                    valid_wrong_to_correct=sum(a['choice_valid'] and a['score']==0 and b['score']==1 for a,b in zip(correct,control))))
    rules=[dict(index=r['index'],prediction=frame_rule(r['question'])) for r in samples['detection_test64']]
    for r,a in zip(samples['detection_test64'],rules):a['detection_score']=score_record(r['record'],a['prediction'])
    rule=aggregate([a['detection_score'] for a in rules])
    atomic(BASE/'detection_full_frame_rule.json',dict(metrics=rule,predictions=rules))
    records=samples['detection_test64']
    effects.append(dict(dataset='detection_test64',comparison='correct_minus_full_frame_rule',**paired_effect(
        [a['detection_score']['iou50']['f1'] for a in answer_sets['detection_test64','correct']],
        [a['detection_score']['iou50']['f1'] for a in rules],[r['image']['rgb_sha256'] for r in records],
        weights=[int(bool(r['record']['detection']['objects'])) for r in records])))
    baselines=[dict(dataset=name,rule='constant_B',records=len(records),accuracy_percent=100*sum(r['answer']=='B' for r in records)/len(records))
               for name,records in samples.items() if name!='detection_test64']
    baselines.append(dict(dataset='detection_test64',rule='full_frame',records=64,positive_macro_F1_IoU50=rule['primary_score'],JSON_valid_percent=rule['JSON_and_coordinate_valid_rate'],negative_correct=0,negative_queries=8))
    save_csv('summary.csv',summary);save_csv('paired_effects.csv',effects);save_csv('answer_changes.csv',changes);save_csv('baselines.csv',baselines)
    with (BASE/'summary.csv').open() as handle:saved=list(csv.DictReader(handle))
    with (BASE/'paired_effects.csv').open() as handle:saved_effects=list(csv.DictReader(handle))
    table={(r['dataset'],r['condition']):r for r in saved};effect_table={(r['dataset'],r['comparison']):r for r in saved_effects}
    lines=[]
    for name in ('RealWorldQA','MMStar'):
        e=effect_table[name,'correct_minus_shuffled'];low,high=float(e['ci95_low']),float(e['ci95_high'])
        verdict='правильная картинка повышает accuracy относительно чужой' if low>0 else 'правильная картинка снижает accuracy относительно чужой' if high<0 else 'интервал включает ноль; направление эффекта не установлено'
        lines.append(f"**{name}: {verdict}. Эффект correct − shuffled = {interval(e)} п.п.**")
    if diagnostics.get('correct',{}).get('counts',{}).get('invalid_JSON_syntax')==64:
        lines+=['','**Ограничение detection:** все 64 ответа correct не проходят строгий JSON-parser. Нулевой F1 этого режима включает сбой выдачи формата и не является самостоятельной оценкой качества локализации. MCQ-выводы выше получены штатным MCQ scorer и сохраняются.']
    lines+=['','# Влияет ли правильное изображение на исходную Qwen2.5-VL-7B?','',
        'Проверена готовая Qwen2.5-VL-7B-Instruct целиком: NF4 double quant языковой части, BF16 родного vision encoder и merger. Нового обучения нет. Это отдельный контроль готовой VLM; он не добавляется к R1–R6 и не устанавливает причинный эффект MoE-архитектуры.','',
        '| Набор | correct, % | shuffled, % | text_only, % | correct − shuffled, п.п. [95% CI] | correct − text_only, п.п. [95% CI] |',
        '| --- | ---: | ---: | ---: | --- | --- |']
    expected_lines=[]
    for name in ('RealWorldQA','MMStar'):
        line='| '+' | '.join([name,*[fmt(table[name,c]['accuracy_percent']) for c in CONDITIONS],
            *[interval(effect_table[name,'correct_minus_'+c]) for c in ('shuffled','text_only')]])+' |'
        lines.append(line);expected_lines.append(line)
    lines+=['',f"В text_only допустимый вариант извлекается в {fmt(table['RealWorldQA','text_only']['valid_choice_percent'])}% ответов RealWorldQA и {fmt(table['MMStar','text_only']['valid_choice_percent'])}% ответов MMStar. Поэтому низкая accuracy этого режима включает отсутствие допустимого завершённого ответа при лимите64 токена. Она не оценивает общие текстовые способности модели; основная проверка соответствия изображения — correct − shuffled."]
    lines+=['','## Смена ответов и валидность','',
        'Изменение выбранного варианта и улучшение accuracy оцениваются отдельно. Смена варианта включает переход в состояние Z, когда штатный scorer не смог извлечь допустимый ответ.','',
        '| Набор | Контроль | Смена варианта, % | Верно → неверно | Неверно → верно |',
        '| --- | --- | ---: | ---: | ---: |']
    for row in changes:
        line=f"| {row['dataset']} | {row['control']} | {fmt(row['changed_choice_percent'])} | {row['correct_to_wrong']} | {row['wrong_to_correct']} |"
        lines.append(line);expected_lines.append(line)
        e=effect_table[row['dataset'],'correct_minus_'+row['control']]
        assert abs(float(e['difference_pp'])-100*(row['correct_to_wrong']-row['wrong_to_correct'])/len(samples[row['dataset']]))<1e-9
    real_shuffle=next(row for row in changes if row['dataset']=='RealWorldQA' and row['control']=='shuffled')
    lines+=['',f"На RealWorldQA после подмены из {real_shuffle['correct_to_wrong']} потерянных правильных ответов {real_shuffle['correct_to_valid_wrong']} стали допустимым, но неверным вариантом; {real_shuffle['correct_to_invalid']} перешли в Z. Поэтому падение accuracy включает и ошибки содержательного выбора, и отказы/неизвлечённые ответы. Разложение переходов в обе стороны сохранено в CSV."]
    lines+=['','| Набор | Условие | Допустимый вариант, % | A | B | C | D | Z |','| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in saved:
        if row['dataset']=='detection_test64':continue
        line='| '+' | '.join([row['dataset'],row['condition'],fmt(row['valid_choice_percent']),*[row['choice_'+c+'_count'] for c in 'ABCDZ']])+' |'
        lines.append(line);expected_lines.append(line)
    for r in baselines[:2]:lines+=['',f"Постоянный ответ B на {r['dataset']}: **{fmt(r['accuracy_percent'])}%** по фактическим эталонам полного набора."]
    lines+=['','## Detection test64','',
        '| Условие | Positive macro F1@IoU0.5 | JSON и координаты валидны, % | Верные пустые ответы на отрицательные запросы |',
        '| --- | ---: | ---: | ---: |']
    for condition in CONDITIONS:
        row=table['detection_test64',condition]
        line=f"| {condition} | {fmt(row['positive_macro_F1_IoU50'])} | {fmt(row['JSON_valid_percent'])} | {row['negative_correct']}/8 |"
        lines.append(line);expected_lines.append(line)
    line=f"| Правило без изображения: рамка [0,0,1000,1000] | {fmt(rule['primary_score'])} | {fmt(rule['JSON_and_coordinate_valid_rate'])} | 0/8 |"
    lines.append(line);expected_lines.append(line)
    for condition in ('shuffled','text_only','full_frame_rule'):
        lines+=['',f"correct − {condition}: **{interval(effect_table['detection_test64','correct_minus_'+condition])} п.п.**"]
    lines+=['','Это та же внутренняя positive-query macro F1 по 56 положительным запросам; отрицательные8 показаны отдельно. Это не COCO mAP. Вопросы требуют JSON и целые координаты0…1000. Используются те же вопросы и строгий scorer, без удаления markdown fences или исправления ответов.',
        'При сбое JSON-формата нулевой F1 не отделяет ошибку выдачи ответа от ошибки локализации. Поэтому ниже отдельно показаны формат, класс и координаты; основной контроль полезного использования изображения проводится на MCQ-наборах.','',
        '| Условие | Невалидный JSON | Неверная схема | Невалидные координаты | Класс не совпал | Нужный класс, неверные координаты |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for condition,d in diagnostics.items():
        names=('invalid_JSON_syntax','invalid_schema','invalid_coordinate_range_or_order','wrong_class_no_target_label','correct_class_wrong_coordinates')
        lines.append('| '+' | '.join([condition,*[str(d['counts'].get(k,0)) for k in names]])+' |')
    lines+=['','## Сопоставление с адаптированным GigaChat','',
        'Ниже приведена основная разность correct − shuffled на тех же вопросах и общей карте подмен. Модели имеют разные архитектуры и предобучение; это внешний контроль работоспособности измерения, а не сравнение архитектур при равных условиях обучения.','',
        '| Модель | Набор | correct − shuffled, п.п. [95% CI] |','| --- | --- | --- |']
    with (ORIGINAL/'paired_effects.csv').open() as handle:old=list(csv.DictReader(handle))
    for row in old:
        if row['dataset']!='detection_test64' and row['comparison']=='correct_minus_shuffled':lines.append(f"| GigaChat {row['method']} | {row['dataset']} | {interval(row)} |")
    for name in ('RealWorldQA','MMStar'):lines.append(f"| Qwen2.5-VL-7B NF4 | {name} | {interval(effect_table[name,'correct_minus_shuffled'])} |")
    lines+=['','## Формулировки для статьи','',
        f"«У исходной Qwen2.5-VL-7B-Instruct с NF4-языковой частью выигрыш правильного изображения относительно реального чужого составил {interval(effect_table['RealWorldQA','correct_minus_shuffled'])} п.п. на RealWorldQA и {interval(effect_table['MMStar','correct_minus_shuffled'])} п.п. на MMStar. Интервалы получены парным bootstrap по изображениям при фиксированных весах и одной заранее заданной перестановке»." ]
    if all(float(effect_table[name,'correct_minus_shuffled']['ci95_low'])>0 for name in ('RealWorldQA','MMStar')):
        lines+=['','«Тот же парный контроль выявляет полезное соответствие изображения вопросу у готовой VLM. В трёх проверенных конфигурациях адаптированного GigaChat положительный эффект не подтверждён. Этот результат характеризует сохранённые конфигурации и не устанавливает причину слабого grounding или общий эффект MoE-архитектуры».']
    lines+=['','## Протокол и ограничения','',
        '- Полные RealWorldQA765 и MMStar1500, исходные frozen вопросы/options/scorer VLMEvalKit. Greedy,64 новых токена, context4096, максимум729 visual tokens. Батчи до8 с одинаковой точной длиной входа, без padding; detection: batch1 и256 новых токенов.',
        '- Та же фиксированная RGB-distinct перестановка seed42, что у GigaChat R2/R5/R6; ни исходное изображение, ни его RGB-дубликат не попадают в shuffled. Размеры и число визуальных токенов сохранены в исходной карте и каждом ответе.',
        '- В text_only на фактическом CUDA-входе проверены отсутствие pixel_values, image_grid_thw и других image/video tensors, нулевое число vision/image/video special tokens. Пустая картинка не используется. Текст вопроса и порядок вариантов неизменны.',
        '- Родной vision encoder, spatial merger и язык Qwen работают на GPU. BF16 features GigaChat не подставляются в Qwen. Число visual tokens проверяется на реальном image_grid_thw родного processor.',
        f"- Для {native_metadata['images_with_different_token_count']} изображений фактическое число native tokens отличается от донорского кэша GigaChat. Пиксели и общая карта подмен сохранены. Исправление упаковки делит первоначальные батчи по фактической длине без padding; завершённые ответы сохранены. Точные counts, SHA расширения и фактические батчи находятся в [native_image_metadata.json](qwen_image_grounding_v1/native_image_metadata.json), [execution_extension.json](qwen_image_grounding_v1/execution_extension.json), [actual_batching_extension.jsonl](qwen_image_grounding_v1/actual_batching_extension.jsonl).",
        '- Перед прогонами воспроизведён прежний native INT4 ответ из internal116 с точным совпадением token IDs. Новый batch wrapper дополнительно проверен при B1. Контрольные примеры каждого режима сохранены до основной оценки.',
        '- 20 000 парных bootstrap-ресемплирований по исходным RGB-изображениям целиком, seed20261130; percentile95% CI. Интервалы относятся к тестовым примерам при фиксированных весах и одной карте подмен; поправки на множественные сравнения нет.',
        '- correct − text_only также меняет длину и позиции контекста, поэтому основной тест соответствия — correct − shuffled. Пересечения с неизвестными корпусами предобучения Qwen не исключены.',
        '- Ревизия Qwen: `'+protocol['revision']+'`; SHA всех исходных файлов сохранены. Прежние оценки GigaChat и internal116 не изменены.','',
        '## Примеры и артефакты','']
    for name in ('RealWorldQA','MMStar'):
        correct=answer_sets[name,'correct'];control=answer_sets[name,'shuffled']
        for predicate,label in ((lambda a,b:a['score'] and not b['score'],'правильная картинка помогла'),(lambda a,b:not a['score'] and b['score'],'чужая картинка дала правильный ответ')):
            found=next((i for i,(a,b) in enumerate(zip(correct,control)) if predicate(a,b)),None)
            if found is not None:
                r=samples[name][found]
                lines.append(f"- {name}, ID `{r['index']}`, {label}: эталон **{r['answer']}**, correct **{correct[found]['choice']}**, shuffled **{control[found]['choice']}**. Image IDs `{correct[found]['source_image_id']}` → `{control[found]['substituted_image_id']}`. [Исходные ответы](qwen_image_grounding_v1/models/{name}/correct/predictions_sorted.jsonl), [подмена](qwen_image_grounding_v1/models/{name}/shuffled/predictions_sorted.jsonl).")
    lines+=['','- [Протокол](qwen_image_grounding_v1/protocol.json), [команды](qwen_image_grounding_v1/commands.sh), [проверочные примеры](qwen_image_grounding_v1/preflight_examples.json).',
        '- [Абсолютные метрики CSV](qwen_image_grounding_v1/summary.csv), [парные интервалы CSV](qwen_image_grounding_v1/paired_effects.csv), [смена ответов CSV](qwen_image_grounding_v1/answer_changes.csv).',
        '- [Все расчёты и диагностика](qwen_image_grounding_v1/analysis.json), [проверка отчёта](qwen_image_grounding_v1/report_validation.json), [исходные SHA модели](qwen_image_grounding_v1/source_manifest.json).',
        '- Пересчёт по пакету metrics без весов и изображений: `CUDA_VISIBLE_DEVICES=\'\' python scripts/report_qwen_image_grounding_v1.py --no-export` (нужны код, pinned scorer и зависимости).',
        '- [Исходная общая карта и результаты GigaChat](IMAGE_GROUNDING_RESULTS.md). Все9 условий и6987 ответов завершены. Прежние оценки GigaChat сохранены без изменений.']
    temporary=REPORT.with_name(REPORT.name+'.tmp');temporary.write_text('\n'.join(lines)+'\n');temporary.replace(REPORT)
    text=REPORT.read_text();assert all(text.splitlines().count(line)==1 for line in expected_lines)
    assert len(saved)==9 and sum(int(r['records']) for r in saved)==6987
    assert input_counts['actual_text_only_rows_verified']==2329
    atomic(BASE/'analysis.json',dict(status='completed',summaries=summary,effects=effects,changes=changes,
        input_counts=dict(input_counts),detection_diagnostics=diagnostics,analysis_source_sha256=sha(Path(__file__)),
        bootstrap_source_sha256=sha(ROOT/'scripts/report_image_grounding_v1.py'),
        preserved_GigaChat_effects_sha256=old_receipt['effects_csv_sha256']))
    atomic(BASE/'report_validation.json',dict(status='passed',independent_Markdown_CSV_table_check=False,
        checked_condition_rows=9,Markdown_table_rows_checked=len(expected_lines),records=6987,
        report_sha256=sha(REPORT),summary_csv_sha256=sha(BASE/'summary.csv'),effects_csv_sha256=sha(BASE/'paired_effects.csv'),
        protocol_sha256=protocol_sha,source_answers_recomputed=True,actual_input_checks=dict(input_counts),updated_unix=time.time()))
    commands=BASE/'commands.sh'
    commands.write_text(commands.read_text().replace('scripts/run_qwen_image_grounding_v1.py','scripts/resume_qwen_image_grounding_v1.py'))
    from scripts.validate_qwen_image_grounding_report_v1 import verify
    verify()
    print(json.dumps(dict(event='qwen_grounding_report_ready',report=str(REPORT),conditions=9,records=6987)),flush=True)
    if not args.no_export:
        for profile in ('metrics','all-final'):
            subprocess.run([sys.executable,str(ROOT/'scripts/prepare_paper_export_v2.py'),'--profile',profile],cwd=ROOT,check=True)

if __name__=='__main__':
    main()
