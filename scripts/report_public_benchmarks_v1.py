#!/usr/bin/env python3
"""CPU-only reporting of complete official public benchmark scores."""
from __future__ import annotations
import csv,json,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'research_results/public_benchmarks_v1'
PLAN=ROOT/'configs/eval/public_benchmark_plan_v1.json'
COUNTS={'RealWorldQA':765,'MMStar':1500,'OCRBench':1000}


def read(path):return json.loads(Path(path).read_text())
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def primary_score(name,metrics):
    if name=='OCRBench':
        raw=float(metrics['Final Score'])
        if not 0<=raw<=1000:raise ValueError('OCRBench raw score outside0..1000')
        return raw,raw/10
    if not isinstance(metrics,list) or len(metrics)!=1 or 'Overall' not in metrics[0]:
        raise ValueError('Expected original one-split VLMEvalKit report_acc result')
    value=float(metrics[0]['Overall'])
    if not 0<=value<=1:raise ValueError('Original MCQ Overall must be in0..1')
    return value*100,value*100


def report():
    if not PLAN.exists():return
    plan=read(PLAN);state=read(BASE/'queue_state.json') if (BASE/'queue_state.json').exists() else {}
    rows=[];complete=0;inferred=0
    for job in plan['jobs']:
        row={k:job[k] for k in ('id','model','vision','method','run','checkpoint_sha256')}
        row['benchmarks']={}
        for name,total in COUNTS.items():
            directory=Path(job['output'])/name
            summary=read(directory/'summary.json') if (directory/'summary.json').exists() else None
            if summary and summary['status']=='completed':
                if (summary['records']!=total or not summary['official_full_score'] or
                    summary['diagnostic_subset'] or summary.get('synthetic_fixture')):
                    raise ValueError('Only complete real benchmark scores may enter the final table')
                native,normalized=primary_score(name,summary['metrics'])
                row['benchmarks'][name]=dict(status='completed',score=native,normalized_percent=normalized,
                    records=total,summary=str((directory/'summary.json').relative_to(ROOT)),
                    predictions_sha256=summary['predictions_sha256'],
                    local_training_image_overlap=summary.get('local_training_image_overlap'))
                complete+=1;inferred+=total
            else:
                progress=read(directory/'progress.json') if (directory/'progress.json').exists() else {}
                count=progress.get('completed',0);inferred+=count
                row['benchmarks'][name]=dict(status='in_progress' if count else 'pending',completed=count,total=total)
        rows.append(row)
    status='completed' if complete==90 else state.get('status','running')
    payload=dict(status=status,updated_UTC=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),
        models=30,completed_evaluations=complete,total_evaluations=90,
        completed_predictions=inferred,total_predictions=30*sum(COUNTS.values()),
        active_job=state.get('active_job'),datasets=plan['datasets'],rows=rows)
    atomic(BASE/'current_metrics.json',payload)
    fields=['model','vision','method','RealWorldQA_accuracy_percent','MMStar_accuracy_percent','OCRBench_raw_1000','OCRBench_percent']
    target=BASE/'comparison.csv';temporary=target.with_suffix(f'.csv.{os.getpid()}.tmp')
    with temporary.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for row in rows:
            values={k:row[k] for k in fields[:3]}
            for name,column in [('RealWorldQA','RealWorldQA_accuracy_percent'),('MMStar','MMStar_accuracy_percent'),('OCRBench','OCRBench_raw_1000')]:
                item=row['benchmarks'][name]
                values[column]=item.get('score','')
                if name=='OCRBench':values['OCRBench_percent']=item.get('normalized_percent','')
            writer.writerow(values)
    temporary.replace(target)
    lines=['# Открытые VLM-бенчмарки: финальные R1–R6','',
        f"Обновлено: {payload['updated_UTC']}. Полных оценок: **{complete}/90**, моделей:30. Статус: `{status}`.",
        f"Сохранено ответов: {inferred}/{payload['total_predictions']}. Активная конфигурация: `{state.get('active_job','—')}`.",'',
        '`giga31` — GigaChat3.1 **10B-A1.8B**: исходная LLM содержит **10.672534 B параметров всего, 1.825174 B активных на токен** (B = 10⁹), без vision encoder, MLP и добавлений R1–R6. Размеры каждого обученного варианта и правила подсчёта: [RESEARCH_METHODS.md](RESEARCH_METHODS.md).','',
        'Полные RealWorldQA (765), MMStar (1500) и OCRBench (1000), без случайного сокращения. Наборы выбраны по таблицам [Qwen2.5-VL](https://arxiv.org/html/2502.13923v1); MMStar/OCRBench также используются в [InternVL3](https://arxiv.org/html/2504.10479v1).',
        'Использованы исходные prompts и scorers pinned VLMEvalKit, MCQ `exact_matching`, без внешнего LLM-судьи. Greedy, до64 новых токенов, context4096, до729 визуальных токенов; NF4+QLoRA для R1/R3/R4/R5/R6 и full weights для R2. Это самостоятельный прогон с зафиксированным бюджетом, не воспроизведение чисел статьи.','',
        '| Модель | Энкодер | Метод | RealWorldQA, % | MMStar, % | OCRBench, /1000 |',
        '| --- | --- | --- | ---: | ---: | ---: |']
    for row in rows:
        scores=[]
        for name in COUNTS:
            item=row['benchmarks'][name]
            scores.append(f"{item['score']:.2f}" if item['status']=='completed' else
                f"{item['completed']}/{item['total']} ответов" if item.get('completed') else '—')
        lines.append('| '+' | '.join([row['model'],row['vision'],row['method'],*scores])+' |')
    lines += ['', '«—» означает, что полный результат ещё не получен. Дробь с числом ответов — прогресс, не accuracy. Для OCRBench процент = raw/10; общей средней по разным бенчмаркам нет.',
        'Проверяется exact decoded-RGB overlap со всеми локальными alignment/A1/SFT/DET train images; число совпадений находится в JSON каждого набора. Стандартные наборы не изменяются и совпавшие примеры не удаляются.',
        'Перед оценкой каждого варианта заново проверены SHA checkpoint, все learned tensors и один прежний native VQA ответ с точным совпадением token IDs. Training weights и checkpoint selection не меняются.',
        'Генерация группируется по одинаковой точной длине prefill, максимум8 запросов, без padding. Группировка зафиксирована в протоколе; позиции добавочных Transformer-блоков R1/R3 сохраняются.',
        '', '[Протокол](PUBLIC_BENCHMARK_PROTOCOL.md) · [JSON](research_results/public_benchmarks_v1/current_metrics.json) · [CSV](research_results/public_benchmarks_v1/comparison.csv).',
        'Отчёт, завершённые predictions, scorer tables и протоколы включены в `sync.sh`; новые веса не создаются. Для продолжающейся серии повторите синхронизацию после появления новых результатов.']
    document=ROOT/'BENCHMARK_RESULTS.md';temporary=document.with_suffix(f'.md.{os.getpid()}.tmp');temporary.write_text('\n'.join(lines)+'\n');temporary.replace(document)
    return payload


if __name__=='__main__':
    value=report()
    if value:print(json.dumps({k:value[k] for k in ('status','completed_evaluations','completed_predictions','total_predictions')}))
