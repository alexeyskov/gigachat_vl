#!/usr/bin/env python3
"""Append verified campaigns without changing relative paths of prior downloads."""
from __future__ import annotations
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));os.environ['CUDA_VISIBLE_DEVICES']=''
from scripts import prepare_paper_export_v1 as legacy

EXPORT_ROOT=ROOT/'exports/paper_v2'
CAMPAIGNS=(('common_pool_v1','common_pool_plan_v1.json',('R4','R5'),True),
           ('qlora_baseline_v1','qlora_baseline_plan_v1.json',('R6',),False))


def campaign_rows(name,plan_name,methods,required):
    plan_path=ROOT/'configs/research'/plan_name
    state_path=ROOT/'runs/research'/name/'queue_state.json'
    if not plan_path.exists() or not state_path.exists():
        if required:raise ValueError('Missing completed campaign: '+name)
        return []
    plan,state=legacy.read(plan_path),legacy.read(state_path)
    if state.get('status')!='completed':
        if required:raise ValueError('Campaign not complete: '+name)
        return []
    result=[]
    jobs=[job for job in plan['jobs'] if job['phase']=='DET']
    if len(jobs)!=6:raise ValueError('Expected six final variants: '+name)
    for job in jobs:
        run=Path(job['output'])
        if run.parent.parent!=ROOT/'runs/research'/name or job['method'] not in methods:
            raise ValueError('Unexpected final run path/method')
        proof=legacy.read(run/'native_reload_proof.json');done=legacy.read(run/'completed.json')
        if (proof['status']!='passed' or proof['mismatches'] or proof['checkpoint_sha256']!=done['checkpoint_sha256']
                or done['steps']!=56 or done['records']!=3529 or proof['heldout_detection_test_records']!=64):
            raise ValueError('Independent final proof differs: '+job['id'])
        checkpoint=(run/'last/state.pt').resolve(strict=True)
        owner=legacy.read(run/'.checkpoint_manager.json')['owner']
        if (checkpoint.parent.parent!=run/'.checkpoint_objects' or
                legacy.read(checkpoint.parent/'.research_checkpoint.json')['owner']!=owner or
                (run/'best').resolve()!=checkpoint.parent):
            raise ValueError('Unowned final checkpoint')
        source=run.parent/'SFT2'
        previous_proof=legacy.read(source/'native_reload_proof.json')
        if previous_proof['status']!='passed' or previous_proof['mismatches']:
            raise ValueError('Before-stage metrics lack a passed predecessor proof')
        before=legacy.read(source/'evaluation/after_internal116.metrics.json')
        after=legacy.read(run/'evaluation/after_internal116.metrics.json')
        test=legacy.read(run/'evaluation/heldout_detection_test.metrics.json')
        if before['records']!=116 or after['records']!=116 or test['records']!=64:
            raise ValueError('Evaluation population differs')
        result.append(dict(id=job['id'],campaign=name,model=job['model_key'],
            vision=job.get('vision_key','qwen25'),method=job['method'],run=str(run.relative_to(ROOT)),
            checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_bytes=checkpoint.stat().st_size,
            checkpoint_sha256=proof['checkpoint_sha256'],VQA_before=before['group_macro_score'],
            VQA_after=after['group_macro_score'],detection_test_F1_IoU50=test['primary_score'],
            detection_test_JSON_valid=test['JSON_and_coordinate_valid_rate'],negative_query_accuracy=test['negative_query_accuracy'],
            VQA_before_source_run=str(source.relative_to(ROOT))))
    return result


def link_payload(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if not os.path.samefile(source,target):raise ValueError('Existing exported payload differs: '+str(target))
    else:os.link(source,target)


def mirror_legacy(source,target):
    """Hardlink large immutable payloads; copy metadata without shared storage."""
    for path in sorted(source.rglob('*')):
        relative=path.relative_to(source);destination=target/relative
        if len(relative.parts)==1 and path.name in ('manifest.json','.export_owner.json'):continue
        if relative.as_posix() in ('README.md','reports/all_final_metrics.json','reports/weight_coverage.json'):continue
        if path.is_symlink():
            if path.name not in ('best','last') or path.readlink().is_absolute():raise ValueError('Unexpected export link')
            destination.parent.mkdir(parents=True,exist_ok=True)
            if os.path.lexists(destination):
                if not destination.is_symlink() or destination.readlink()!=path.readlink():raise ValueError('Role pointer changed')
            else:destination.symlink_to(path.readlink(),target_is_directory=True)
        elif path.is_file():
            if path.suffix=='.pt' or path.name=='evaluation_assets.tar.zst':link_payload(path,destination)
            else:
                destination.parent.mkdir(parents=True,exist_ok=True)
                if destination.exists() and os.path.samefile(path,destination):raise ValueError('Metadata must not alias v1')
                shutil.copy2(path,destination)


def append_contract(previous,current):
    if previous['version']!=2 or previous['profile']!=current['profile']:raise ValueError('Export contract version/profile differs')
    rows={row['id']:row for row in current['rows']}
    if any(rows.get(row['id'])!=row for row in previous['rows']):
        raise ValueError('Previously exported metrics/weights changed; only new campaigns may be appended')


def copy_public_benchmarks(output):
    """Export reports and closed prediction journals; omit images/cache/pilot."""
    source=ROOT/'research_results/public_benchmarks_v1'
    if not source.exists():return None
    destination=output/source.relative_to(ROOT)
    destination.mkdir(parents=True,exist_ok=True)
    for path in source.iterdir():
        if path.is_file() and path.suffix in ('.json','.csv','.md'):
            shutil.copy2(path,destination/path.name)
    models=source/'models'
    if models.exists():
        for model in models.iterdir():
            if not model.is_dir() or model.is_symlink():continue
            target=destination/'models'/model.name;target.mkdir(parents=True,exist_ok=True)
            for name in ('model_loading.json','native_loading_and_replay.json','completed.json'):
                if (model/name).is_file():shutil.copy2(model/name,target/name)
            for name in ('RealWorldQA','MMStar','OCRBench'):
                dataset=model/name
                if not dataset.is_dir():continue
                target_data=target/name;target_data.mkdir(parents=True,exist_ok=True)
                finished=(dataset/'summary.json').is_file() and legacy.read(dataset/'summary.json').get('status')=='completed'
                for path in dataset.iterdir():
                    if path.is_symlink() or not path.is_file():continue
                    allowed=(path.suffix in ('.json','.jsonl','.csv','.xlsx') if finished else
                             path.name in ('protocol.json','progress.json','inference_grouping.json'))
                    if allowed:shutil.copy2(path,target_data/path.name)
    plan=ROOT/'configs/eval/public_benchmark_plan_v1.json'
    if plan.is_file():
        target=output/plan.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(plan,target)
    metrics=source/'current_metrics.json'
    validation=source/'recomputed_metrics/validation.json'
    if validation.is_file():
        target=destination/'recomputed_metrics/validation.json';target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(validation,target)
    return legacy.read(metrics).get('completed_evaluations',0) if metrics.is_file() else 0


def copy_spatial_grounding(output, profile):
    study = ROOT / "research_results/spatial_grounding_v2"
    files = [ROOT / "R7_PROTOCOL.md", study / "STATUS.md", study / "protocol.json", study / "R5_training_routes.json"]
    weights = {}
    for method in ("R2", "R5", "R6"):
        run = study / method
        files.extend(run / name for name in ("selection.json", "training.json", "fresh_pairs.json"))
        files.extend(run.glob("routing_*.json"))
        for summary in run.glob("public/*/*/summary.json"):
            files.extend(summary.parent / name for name in ("protocol.json", "predictions.jsonl", "batch_replay.json", "summary.json"))
        if profile == "all-final" and (run / "selection.json").exists():
            path = ROOT / "runs/research/spatial_grounding_v2" / method / "best.pt"
            digest = legacy.read(run / "selection.json")["sha256"]
            if legacy.sha(path) != digest:
                raise ValueError("Selected spatial weights changed")
            relative = str(path.relative_to(ROOT))
            link_payload(path, output / relative)
            weights[relative] = dict(sha256=digest, bytes=path.stat().st_size)
    receipt = study / "report_validation.json"
    if receipt.exists():
        report = study.parent / "SPATIAL_GROUNDING_RESULTS.md"
        proof = legacy.read(receipt)
        if legacy.sha(report) != proof["report_sha256"] or legacy.sha(study / "summary.csv") != proof["summary_sha256"]:
            raise ValueError("Spatial grounding report changed")
        files.extend([receipt, report, study / "summary.csv"])
    for path in files:
        if path.is_file():
            destination = output / path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
    return weights


def copy_route_refinement(output, profile):
    study = ROOT / "research_results/route_refinement_v1"
    if not (study / "protocol.json").is_file():
        return {}
    files = [p for p in study.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl", ".csv", ".md")]
    weights = {}
    if (study / "validation.json").is_file():
        report = study.parent / "ROUTE_REFINEMENT_RESULTS.md"
        receipt = legacy.read(study / "validation.json")
        if legacy.sha(report) != receipt["report_sha256"] or legacy.sha(study / "summary.csv") != receipt["csv_sha256"]:
            raise ValueError("Routing report differs from its validation receipt")
        if legacy.sha(study / "greedy_summary.csv") != receipt["greedy_csv_sha256"]:
            raise ValueError("Routing generation scores changed")
        files.append(report)
    for path in files:
        destination = output / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    if profile == "all-final":
        for receipt in study.glob("R*/*/completed.json"):
            info = legacy.read(receipt)
            if info["arm"] == "parent":
                continue
            path = ROOT / "runs/research/route_refinement_v1" / info["method"] / info["arm"] / "best.pt"
            if legacy.sha(path) != info["sha256"]:
                raise ValueError("Routing delta differs from its evaluation receipt")
            relative = str(path.relative_to(ROOT))
            link_payload(path, output / relative)
            weights[relative] = dict(sha256=info["sha256"], bytes=path.stat().st_size)
    return weights


def copy_publication_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + '.tmp')
    shutil.copy2(source, temp)
    # An evaluator may be appending its next prediction while we take the snapshot.
    if source.suffix == '.jsonl' and temp.stat().st_size:
        with temp.open('rb+') as handle:
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b'\n':
                end = handle.tell()
                boundary = 0
                while end:
                    start = max(0, end - 65536)
                    handle.seek(start)
                    pos = handle.read(end - start).rfind(b'\n')
                    if pos >= 0:
                        boundary = start + pos + 1
                        break
                    end = start
                handle.seek(boundary)
                try:
                    json.loads(handle.read())
                except (ValueError, UnicodeDecodeError):
                    handle.truncate(boundary)
    temp.replace(target)


def copy_report_documents(output):
    """Discover report artifacts while excluding raw data and unpublished scratch files."""
    results = ROOT / 'research_results'
    publications = results / 'continuations'
    project_guides = {'README.md', 'AGENTS.md', 'eval.md', 'chat_inference.md'}
    documents = {p for ext in ('*.md', '*.csv') for p in ROOT.glob(ext)
                 if p.name not in project_guides and not p.name.startswith('.')}
    for path in results.rglob('*'):
        parts = path.relative_to(results).parts
        if not path.is_file() or path.is_symlink() or any(part.startswith('.') for part in parts):
            continue
        if path.is_relative_to(publications):
            if path.suffix.lower() in {'.md', '.csv', '.tsv', '.json', '.jsonl', '.yaml', '.yml',
                                       '.txt', '.svg', '.png', '.pdf', '.parquet'}:
                documents.add(path)
        elif path.suffix in ('.md', '.csv'):
            documents.add(path)
        elif parts[0] == 'public_benchmarks_v1':
            continue  # copy_public_benchmarks selects completed evaluations.
        elif path.name.endswith(('predictions.jsonl', 'metrics.json', 'summary.json', 'protocol.json', 'results.json')):
            documents.add(path)
        elif path.name in ('report.json', 'report_validation.json', 'best_last_by_arm.json', 'metrics_before_filter.json',
                           'routed_retirement_completed.json', 'live_status.json'):
            documents.add(path)
        elif path.suffix == '.xlsx' and parts[0] in ('image_grounding_v1', 'qwen_image_grounding_v1'):
            documents.add(path)
    for source in sorted(documents):
        if source.is_file() and not source.is_symlink():
            copy_publication_file(source, output / source.relative_to(ROOT))


def export_verified_weight(path, digest, output):
    if path.resolve(strict=True) != path or legacy.sha(path) != digest:
        raise ValueError('Weight differs from its training receipt: ' + str(path))
    relative = path.relative_to(ROOT)
    link_payload(path, output / relative)
    return str(relative), dict(bytes=path.stat().st_size, sha256=digest)


def copy_earlier_runs(output, profile, final_runs):
    """Include completed stages' saved results, even when their weights were retired."""
    research = ROOT / 'runs/research'
    weights = {}
    for done in sorted(research.rglob('completed.json')):
        run = done.parent
        relative = run.relative_to(ROOT)
        if str(relative) in final_runs or not (run / 'resolved_config.json').is_file():
            continue
        if run.parent in (research / 'additive_visual_v1', research / 'fixed_capacity_eval_v5') and run.name.endswith('__SFT'):
            best = run / 'best/state.pt'
            proof_file = run / 'native_reload_proof.json'
            retired = (run / 'checkpoint_pruned.json').is_file() or (run / 'weights_retired.json').is_file()
            if best.is_file() or (proof_file.is_file() and not retired):
                checkpoint = best.resolve(strict=True)
                proof = legacy.read(proof_file)
                if (checkpoint.parent.parent != run / '.checkpoint_objects'
                        or checkpoint != (run / 'last/state.pt').resolve(strict=True)
                        or legacy.read(checkpoint.parent / '.research_checkpoint.json')['owner']
                        != legacy.read(run / '.checkpoint_manager.json')['owner']
                        or proof['status'] != 'passed' or proof['mismatches']):
                    raise ValueError('Invalid final SFT checkpoint: ' + str(run))
                legacy.copy_metadata(run, output / relative)
                if profile == 'all-final':
                    name, receipt = export_verified_weight(checkpoint, proof['checkpoint_sha256'], output)
                    weights[name] = receipt
                continue
        # Retained scores, predictions and configs also cover earlier budget18
        # experiments and the before-detection stages of R4/R5/R6.
        files = list(run.glob('*.json')) + list(run.glob('*.jsonl'))
        for folder in ('selection', 'evaluation'):
            files.extend((run / folder).rglob('*'))
        for source in files:
            if (source.is_file() and not source.is_symlink() and not source.name.startswith('.')
                    and source.suffix in ('.json', '.jsonl', '.csv', '.md')):
                copy_publication_file(source, output / source.relative_to(ROOT))
    return weights


def copy_projectors(output, profile):
    folder = ROOT / 'runs/research/additive_visual_v1/projectors'
    proof_file = ROOT / 'research_results/storage_retirement_v1/projector_dependencies_after.json'
    if not folder.exists() and not proof_file.exists():
        return {}
    proof = legacy.read(proof_file)
    if proof['status'] != 'passed':
        raise ValueError('Missing verified projector dependencies')
    copy_publication_file(proof_file, output / proof_file.relative_to(ROOT))
    weights = {}
    if profile == 'all-final':
        for pair in proof['pairs']:
            path = ROOT / pair['artifact']
            if path.parent != folder or path.suffix != '.pt':
                raise ValueError('Unexpected projector path: ' + str(path))
            name, receipt = export_verified_weight(path, pair['artifact_sha256'], output)
            weights[name] = receipt
        if set(weights) != {str(path.relative_to(ROOT)) for path in folder.glob('*.pt')}:
            raise ValueError('Projector files differ from the verified inventory')
    return weights


def continuation_weights(output, profile):
    if profile != 'all-final':
        return {}
    weights = {}
    for receipt in sorted((ROOT/'research_results/continuations').glob('*/weights.json')):
        if receipt.is_symlink() or receipt.parent.is_symlink():
            raise ValueError('Weight receipts must be regular publication files')
        namespace = ROOT/'runs/research'/receipt.parent.name
        for relative, proof in legacy.read(receipt).items():
            path = ROOT / relative
            if (Path(relative).is_absolute() or path.resolve() != path or not path.is_relative_to(namespace)
                    or path.name not in ('best.pt', 'selected.pt') or not path.is_file()
                    or path.stat().st_size != proof['bytes'] or legacy.sha(path) != proof['sha256']):
                raise ValueError('Invalid published weight in ' + str(receipt))
            target = output / relative
            if target.exists() and not os.path.samefile(path, target):
                # A later verified selection may replace the same best.pt, atomically.
                temporary = target.with_name(target.name + '.tmp')
                temporary.unlink(missing_ok=True)
                os.link(path, temporary)
                temporary.replace(target)
            else:
                link_payload(path, target)
            weights[relative] = proof
    return weights



def build(profile):
    legacy.EXPORT_ROOT.mkdir(parents=True,exist_ok=True)
    with (legacy.EXPORT_ROOT/'.prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        original=legacy.build(profile)
    base_rows=[dict(row,campaign='detection_mix_v1') for row in legacy.final_rows()]
    extra=[row for campaign in CAMPAIGNS for row in campaign_rows(*campaign)]
    rows=base_rows+extra
    if len(rows) not in (24,30) or len({row['id'] for row in rows})!=len(rows):raise ValueError('Expected24 or30 distinct final variants')
    output=EXPORT_ROOT/profile;output.mkdir(parents=True,exist_ok=True);legacy.disk_guard(output,32*2**20)
    contract=dict(version=2,profile=profile,rows=rows)
    owner=output/'.export_owner.json'
    if owner.exists():append_contract(legacy.read(owner),contract)
    mirror_legacy(legacy.EXPORT_ROOT/profile,output)
    repair_manifest = output / 'research_results/grounded_continuation_v1/weights.json'
    repair_weights = {}
    if profile == 'all-final' and repair_manifest.is_file():
        repair_weights = legacy.read(repair_manifest)
        namespace = Path('runs/research/grounded_continuation_v1')
        expected = {str(namespace / method / 'selected.pt') for method in ('R2', 'R5', 'R6')}
        expected.add(str(namespace / 'concepts/best.pt'))
        if set(repair_weights) != expected:
            raise ValueError('Expected the three selected deltas and their shared visual head')
        for relative, proof in repair_weights.items():
            source = ROOT / relative
            if source.stat().st_size != proof['bytes'] or legacy.sha(source) != proof['sha256']:
                raise ValueError('Grounding continuation weights differ from report: ' + relative)
            link_payload(source, output / relative)
        # The published first-stage comparison uses a different selected MLP
        # for each parent than the final semantic adapter in weights.json.
        for method in ('R2', 'R5', 'R6'):
            training = legacy.read(repair_manifest.parent / method / 'training_complete.json')
            path = ROOT / namespace / method / 'best.pt'
            relative, proof = export_verified_weight(path, training['best_sha256'], output)
            repair_weights[relative] = proof
    direct_manifest = output / 'research_results/direct_grounding_v1/weights.json'
    direct_weights = {}
    if profile == 'all-final' and direct_manifest.is_file():
        direct_weights = legacy.read(direct_manifest)
        expected = {f'runs/research/direct_grounding_v1/{method}/best.pt'
                    for method in ('R2', 'R5', 'R6')}
        if set(direct_weights) != expected:
            raise ValueError('Expected three numeric grounded adapters')
        for relative, proof in direct_weights.items():
            source = ROOT / relative
            if source.stat().st_size != proof['bytes'] or legacy.sha(source) != proof['sha256']:
                raise ValueError('Direct grounding checkpoint differs from its proof')
            link_payload(source, output / relative)
    for row in extra:
        run=ROOT/row['run'];destination=output/row['run']
        legacy.copy_metadata(run,destination)
        predecessor=ROOT/row['VQA_before_source_run']
        provenance={}
        for suffix in ('metrics.json','predictions.jsonl'):
            source=predecessor/'evaluation'/('after_internal116.'+suffix)
            target=destination/'evaluation'/('before_internal116.'+suffix)
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
            provenance[suffix]=dict(source=str(source.relative_to(ROOT)),sha256=legacy.sha(source))
        legacy.atomic(destination/'evaluation/before_internal116.origin.json',dict(
            scope='Saved verified SFT2 responses copied for before/after comparison; no new inference run',files=provenance))
        if profile=='all-final':link_payload(ROOT/row['checkpoint'],output/row['checkpoint'])
    if profile=='all-final':
        covered=set(original['archives'][0]['members'])
        needed={name for name,_ in legacy.evaluation_assets(extra)}
        if not needed<=covered:raise ValueError('New models require assets outside the verified shared archive')
    for name in ('RESEARCH_RESULTS.md','RESEARCH_RESULTS_LEGACY_512.md',
                 'RESEARCH_METHODS.md','RESEARCH_PARAMETER_COUNTS.json',
                 'BENCHMARK_RESULTS.md','PUBLIC_BENCHMARK_PROTOCOL.md'):
        if (ROOT/name).is_file():shutil.copy2(ROOT/name,output/name)
    public_evaluations=copy_public_benchmarks(output)
    spatial_weights=copy_spatial_grounding(output,profile)
    route_weights=copy_route_refinement(output,profile)
    copy_report_documents(output)
    published_weights=continuation_weights(output,profile)
    earlier_weights = copy_earlier_runs(output, profile, {row['run'] for row in rows})
    projector_weights = copy_projectors(output, profile)
    for campaign,_,_,_ in CAMPAIGNS:
        directory=ROOT/'research_results'/campaign
        for name in ('current_metrics.json','current_metrics.md','comparison.csv'):
            source=directory/name
            if source.is_file():
                target=output/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    reports=output/'reports'
    legacy.atomic(reports/'all_final_metrics.json',dict(schema_version=2,final_metric_rows=len(rows),metric_scale='0-100',
        VQA='internal116 single-teacher-reference macro; not official benchmark',
        detection='positive-query macro F1@IoU0.5 on64test; not COCO AP',rows=rows))
    legacy.atomic(reports/'weight_coverage.json',[dict(id=row['id'],VQA_after=row['VQA_after'],weights_in_export=profile=='all-final') for row in rows])
    fields=('id','campaign','model','vision','method','VQA_before','VQA_after','detection_test_F1_IoU50','negative_query_accuracy')
    with (reports/'comparison_all_final.csv.tmp').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    (reports/'comparison_all_final.csv.tmp').replace(reports/'comparison_all_final.csv')
    selected=rows if profile=='all-final' else []
    weight_files = len(selected) + sum(map(len, (repair_weights, direct_weights, spatial_weights,
                                                route_weights, published_weights, earlier_weights, projector_weights)))
    campaign_summary=('Включены все30 вариантов:18 R1/R2/R3,6 R4/R5 и6 R6.' if len(rows)==30 else
        'Включены прежние18 вариантов R1/R2/R3 и6 R4/R5; R6 добавляется автоматически, когда вся его серия пройдёт native proofs.')
    repair_note = ''
    if repair_manifest.is_file():
        repair_note = ('\nДообучение GigaChat R2, R5 и R6 описано в research_results/GROUNDING_REPAIR_RESULTS.md. '
                       'Папка research_results/grounded_continuation_v1 содержит ответы и таблицы.')
        if repair_weights:
            repair_note += (' В runs/research/grounded_continuation_v1 лежат выбранные MLP первого этапа, '
                            'финальные адаптеры R2/R5/R6 и общая зрительная голова.\n')
    if direct_manifest.is_file():
        repair_note += ('\nПроверка адаптера с непрерывным входом описана в '
                        'research_results/DIRECT_GROUNDING_RESULTS.md. '
                        'Ответы и таблицы собраны в research_results/direct_grounding_v1.\n')
        if direct_weights:
            repair_note += 'Три выбранных адаптера находятся в runs/research/direct_grounding_v1.\n'
    (output/'README.md').write_text(f'''# Итоговый пакет результатов

В основной таблице R1–R6 — {len(rows)} вариантов. Профиль — {profile}. Всего файлов обученных весов в пакете — {weight_files}.
{campaign_summary}
{repair_note}
Для основной таблицы сохранён один финальный checkpoint на конфигурацию. Также включены результаты
завершённых ранних запусков, в том числе запусков, веса которых уже удалены с сервера.
В полном профиле добавлены финальные SFT-веса additive_visual_v1 и fixed_capacity_eval_v5,
обученные проекторы и опубликованные адаптеры. Пути, размеры и SHA-256 весов перечислены в manifest.json.
Базовые HF модели берутся по pinned repo/revision; QLoRA-веса требуют соответствующую frozen LLM. Код берётся через Git.
Описание R1–R6 и таблицы общих/активных параметров: RESEARCH_METHODS.md.
Точные целые числа и правило подсчёта: RESEARCH_PARAMETER_COUNTS.json.
Открытые бенчмарки: BENCHMARK_RESULTS.md и PUBLIC_BENCHMARK_PROTOCOL.md.
Завершённые predictions и scorer tables добавляются при повторной синхронизации, без новых весов.

Относительные пути, байты и mtime прежних18 checkpoint и evaluation_assets.tar.zst сохранены.
Для продолжения используйте тот же локальный каталог: rsync пропустит готовые файлы и использует .rsync-partial.
Сжатие rsync действует при передаче; checkpoint локально остаются в исходном формате, без переквантования.
Профиль metrics не содержит весов/изображений и достаточен для пересчёта сохранённых ответов без GPU.

Из Git-копии проекта:
```bash
python3 scripts/recompute_paper_metrics_v1.py --bundle /путь/к/этому/каталогу
```
before_internal116 для новых вариантов — исходные сохранённые ответы SFT2, а не повторная генерация.
Их источник и SHA записаны в evaluation/before_internal116.origin.json.
Чтобы повторить генерацию, нужны собственно веса, код и настроенные локальные пути к моделям и assets.
Оценочные изображения и исходные признаки для обоих энкодеров распаковываются из корня полной копии:
```bash
zstd -dc evaluation_assets.tar.zst | tar -xf -
```
VQA116 — внутренняя teacher-reference macro; detection F1 — не COCO AP.
''')
    payload_bytes=sum(path.stat().st_size for path in output.rglob('*') if path.is_file() and not path.is_symlink()
                      and path.name not in ('manifest.json','.export_owner.json'))
    manifest=dict(status='ready',version=2,profile=profile,created_UTC=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),
        final_metric_rows=len(rows),selected_weights=selected,weight_files=weight_files,download_bytes=payload_bytes,
        grounding_continuation_payloads=repair_weights,
        direct_grounding_payloads=direct_weights,spatial_grounding_payloads=spatial_weights,
        route_refinement_payloads=route_weights,continuation_payloads=published_weights,
        earlier_sft_payloads=earlier_weights,projector_payloads=projector_weights,
        previous18_weight_bytes=sum(row['checkpoint_bytes'] for row in base_rows) if selected else 0,
        additional_weight_bytes=sum(row['checkpoint_bytes'] for row in extra) if selected else 0,
        original_selected_weight_bytes=sum(row['checkpoint_bytes'] for row in selected),
        archives=original['archives'],checkpoint_bytes_changed=False,original_server_weights_deleted=False,
        prior_download_relative_paths_and_mtimes_preserved=True,all_final_weights_included=profile=='all-final')
    if public_evaluations is not None:
        manifest.update(public_benchmark_completed_evaluations=public_evaluations,public_benchmark_total_evaluations=90,
                        public_benchmark_images_and_feature_cache_included=False)
    legacy.atomic(owner,contract);legacy.atomic(output/'manifest.json',manifest)
    legacy.emit('export_ready',version=2,profile=profile,variants=len(rows),weights=weight_files,
                grounding_continuation_payloads=len(repair_weights),direct_grounding_payloads=len(direct_weights),
                download_GiB=round(payload_bytes/2**30,3))
    return manifest


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--profile',choices=('metrics','all-final'),default='all-final')
    args=parser.parse_args();EXPORT_ROOT.mkdir(parents=True,exist_ok=True)
    with (EXPORT_ROOT/'.prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);build(args.profile)


if __name__=='__main__':main()
