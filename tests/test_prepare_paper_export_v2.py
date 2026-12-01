import os
from pathlib import Path

import pytest
from scripts import prepare_paper_export_v2 as export


def test_legacy_payload_paths_inode_and_mtime_preserved_metadata_independent(tmp_path):
    source=tmp_path/'v1';target=tmp_path/'v2'
    (source/'runs/cell/.checkpoint_objects/final').mkdir(parents=True)
    payload=source/'runs/cell/.checkpoint_objects/final/state.pt';payload.write_bytes(b'unchanged trained weights')
    (source/'runs/cell/last').symlink_to('.checkpoint_objects/final')
    (source/'evaluation_assets.tar.zst').write_bytes(b'unchanged compressed assets')
    (source/'metadata.json').write_text('{}')
    (source/'manifest.json').write_text('{}')
    export.mirror_legacy(source,target)
    relative=payload.relative_to(source)
    assert os.path.samefile(payload,target/relative)
    assert payload.stat().st_mtime_ns==(target/relative).stat().st_mtime_ns
    assert os.path.samefile(source/'evaluation_assets.tar.zst',target/'evaluation_assets.tar.zst')
    assert not os.path.samefile(source/'metadata.json',target/'metadata.json')
    assert (target/'runs/cell/last').readlink()==Path('.checkpoint_objects/final')
    assert not (target/'manifest.json').exists()


def test_existing_export_can_only_append_unchanged_campaign_rows():
    previous=dict(version=2,profile='all-final',rows=[dict(id='old',checkpoint_sha256='same')])
    export.append_contract(previous,dict(version=2,profile='all-final',rows=previous['rows']+[dict(id='new')]))
    with pytest.raises(ValueError,match='changed'):
        export.append_contract(previous,dict(version=2,profile='all-final',rows=[dict(id='old',checkpoint_sha256='different')]))


def test_optional_running_campaign_is_not_published_as_final(tmp_path,monkeypatch):
    import json
    monkeypatch.setattr(export,'ROOT',tmp_path)
    plan=tmp_path/'configs/research/optional.json';plan.parent.mkdir(parents=True)
    plan.write_text(json.dumps(dict(jobs=[])))
    state=tmp_path/'runs/research/optional/queue_state.json';state.parent.mkdir(parents=True)
    state.write_text(json.dumps(dict(status='running')))
    assert export.campaign_rows('optional','optional.json',('R6',),False)==[]
    with pytest.raises(ValueError,match='not complete'):
        export.campaign_rows('optional','optional.json',('R6',),True)
def test_public_export_omits_live_journal_pilot_and_feature_cache(tmp_path,monkeypatch):
    from scripts import prepare_paper_export_v2 as export
    monkeypatch.setattr(export,'ROOT',tmp_path)
    source=tmp_path/'research_results/public_benchmarks_v1'
    (source/'pilot_batch4_v1').mkdir(parents=True)
    (source/'pilot_batch4_v1/predictions.jsonl').write_text('pilot\n')
    (source/'current_metrics.json').write_text('{"completed_evaluations":1}')
    model=source/'models/fixture';model.mkdir(parents=True)
    (model/'model_loading.json').write_text('{}')
    for name,complete in [('RealWorldQA',True),('MMStar',False)]:
        folder=model/name;folder.mkdir()
        (folder/'progress.json').write_text('{}')
        (folder/'predictions.jsonl').write_text('closed\n' if complete else 'partial')
        (folder/'summary.json').write_text('{"status":"completed"}' if complete else '{"status":"inference_completed"}')
        (folder/'predictions.xlsx').write_bytes(b'scorer input')
    output=tmp_path/'export';output.mkdir()
    assert export.copy_public_benchmarks(output)==1
    copied=output/'research_results/public_benchmarks_v1'
    assert (copied/'models/fixture/RealWorldQA/predictions.jsonl').read_text()=='closed\n'
    assert (copied/'models/fixture/RealWorldQA/predictions.xlsx').is_file()
    assert (copied/'models/fixture/MMStar/progress.json').is_file()
    assert not (copied/'models/fixture/MMStar/predictions.jsonl').exists()
    assert not (copied/'pilot_batch4_v1').exists()


def test_future_study_exports_reports_and_only_verified_final_weights(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(export, 'ROOT', tmp_path)
    results = tmp_path / 'research_results'
    study = results / 'continuations/future_study'
    nested = study / 'new_dataset'
    nested.mkdir(parents=True)
    (nested / 'answers.jsonl').write_text('{"id":1}\n{"id":')
    (nested / 'new_table.tsv').write_text('id\tscore\n1\t1\n')
    (nested / 'complete.jsonl').write_text('{"id":1}')
    (nested / 'last.pt').write_bytes(b'optimizer')
    pilot = results / 'public_benchmarks_v1/pilot'
    pilot.mkdir(parents=True)
    (pilot / 'predictions.jsonl').write_text('private pilot\n')
    weight = tmp_path / 'runs/research/future_study/best.pt'
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b'final adapter')
    rel = str(weight.relative_to(tmp_path))
    proof = {rel: {'bytes': weight.stat().st_size, 'sha256': export.legacy.sha(weight)}}
    (study / 'weights.json').write_text(json.dumps(proof))
    for profile in ('metrics','all-final'):
        bundle = tmp_path/profile
        export.copy_report_documents(bundle)
        published = bundle / nested.relative_to(tmp_path)
        assert (published/'answers.jsonl').read_text() == '{"id":1}\n'
        assert (published/'complete.jsonl').read_text() == '{"id":1}'
        assert (published/'new_table.tsv').is_file()
        assert not (published/'last.pt').exists()
        assert not (bundle / pilot.relative_to(tmp_path) / 'predictions.jsonl').exists()
        weights = export.continuation_weights(bundle, profile)
        assert weights == (proof if profile == 'all-final' else {})
        assert (bundle / rel).exists() == (profile == 'all-final')
    weight.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Invalid published weight'):
        export.continuation_weights(tmp_path/'all-final','all-final')


def test_earlier_runs_keep_scores_and_export_verified_sft_objects(tmp_path, monkeypatch):
    monkeypatch.setattr(export, 'ROOT', tmp_path)
    run = tmp_path / 'runs/research/fixed_capacity_eval_v5/arm__P1__SFT'
    obj = run / '.checkpoint_objects/final'
    obj.mkdir(parents=True)
    checkpoint = obj / 'state.pt'
    checkpoint.write_bytes(b'completed SFT')
    for role in ('best', 'last'):
        (run / role).symlink_to(obj.relative_to(run))
    for path in (run / '.checkpoint_manager.json', obj / '.research_checkpoint.json'):
        export.legacy.atomic(path, {'owner': 'arm'})
    export.legacy.atomic(run / 'native_reload_proof.json', {
        'status': 'passed', 'mismatches': [], 'checkpoint_sha256': export.legacy.sha(checkpoint),
    })
    retired = tmp_path / 'runs/research/retired_budget18'
    for folder in (run, retired):
        export.legacy.atomic(folder / 'completed.json', {'steps': 1})
        export.legacy.atomic(folder / 'resolved_config.json', {'stage': 'SFT'})
        (folder / 'selection').mkdir()
        (folder / 'selection/best.predictions.jsonl').write_text('{"answer":1}\n')
    for profile in ('metrics', 'all-final'):
        bundle = tmp_path / profile
        weights = export.copy_earlier_runs(bundle, profile, set())
        for folder in (run, retired):
            assert (bundle / folder.relative_to(tmp_path) / 'selection/best.predictions.jsonl').is_file()
        best = bundle / run.relative_to(tmp_path) / 'best/state.pt'
        if profile == 'all-final':
            assert best.samefile(checkpoint)
            assert set(weights) == {str(checkpoint.relative_to(tmp_path))}
        else:
            assert not best.exists() and not weights
    checkpoint.write_bytes(b'changed')
    with pytest.raises(ValueError, match='training receipt'):
        export.copy_earlier_runs(tmp_path/'all-final', 'all-final', set())


def test_projectors_follow_verified_inventory(tmp_path, monkeypatch):
    monkeypatch.setattr(export, 'ROOT', tmp_path)
    path = tmp_path / 'runs/research/additive_visual_v1/projectors/arm.pt'
    path.parent.mkdir(parents=True)
    path.write_bytes(b'learned projector')
    relative = str(path.relative_to(tmp_path))
    proof = tmp_path / 'research_results/storage_retirement_v1/projector_dependencies_after.json'
    export.legacy.atomic(proof, {'status': 'passed', 'pairs': [
        {'artifact': relative, 'artifact_sha256': export.legacy.sha(path)},
    ]})
    assert export.copy_projectors(tmp_path/'metrics', 'metrics') == {}
    assert not (tmp_path/'metrics'/relative).exists()
    assert set(export.copy_projectors(tmp_path/'all-final', 'all-final')) == {relative}
    assert (tmp_path/'all-final'/relative).samefile(path)
    (path.parent/'unverified.pt').write_bytes(b'unlisted')
    with pytest.raises(ValueError, match='inventory'):
        export.copy_projectors(tmp_path/'all-final', 'all-final')
