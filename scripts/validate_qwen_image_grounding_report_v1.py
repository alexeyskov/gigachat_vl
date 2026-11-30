#!/usr/bin/env python3
"""Independent, standard-library Markdown/CSV checks for the native VLM control."""
import csv, hashlib, json, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'research_results/qwen_image_grounding_v1'
ORIGINAL=ROOT/'research_results/image_grounding_v1'
REPORT=ROOT/'research_results/QWEN_IMAGE_GROUNDING_RESULTS.md'

def verify():
    def load(name):
        with (BASE/name).open() as handle:return list(csv.DictReader(handle))
    def number(value):return format(float(value),'.2f')
    def interval(r):return number(r['difference_pp'])+' ['+number(r['ci95_low'])+'; '+number(r['ci95_high'])+']'
    def file_sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    summary=load('summary.csv');effects=load('paired_effects.csv');changes=load('answer_changes.csv')
    assert len(summary)==9 and sum(int(r['records']) for r in summary)==6987
    conditions=('correct','shuffled','text_only')
    table={(r['dataset'],r['condition']):r for r in summary}
    assert set(table)=={(d,c) for d in ('RealWorldQA','MMStar','detection_test64') for c in conditions}
    effect={(r['dataset'],r['comparison']):r for r in effects}
    text=REPORT.read_text();lines=text.splitlines();checked=0
    def check(cells):
        nonlocal checked
        expected='| '+' | '.join(cells)+' |'
        assert lines.count(expected)==1,expected
        checked+=1
    for name in ('RealWorldQA','MMStar'):
        check([name,*[number(table[name,c]['accuracy_percent']) for c in conditions],
            *[interval(effect[name,'correct_minus_'+c]) for c in ('shuffled','text_only')]])
    for r in changes:
        check([r['dataset'],r['control'],number(r['changed_choice_percent']),r['correct_to_wrong'],r['wrong_to_correct']])
        e=effect[r['dataset'],'correct_minus_'+r['control']];n=int(table[r['dataset'],'correct']['records'])
        assert abs(float(e['difference_pp'])-100*(int(r['correct_to_wrong'])-int(r['wrong_to_correct']))/n)<1e-9
        assert abs(float(r['changed_choice_percent'])-100*int(r['changed_choice_count'])/n)<1e-9
        assert int(r['correct_to_wrong'])==int(r['correct_to_invalid'])+int(r['correct_to_valid_wrong'])
        assert int(r['wrong_to_correct'])==int(r['invalid_to_correct'])+int(r['valid_wrong_to_correct'])
        if r['dataset']=='RealWorldQA' and r['control']=='shuffled':
            assert f"из {r['correct_to_wrong']} потерянных правильных ответов {r['correct_to_valid_wrong']} стали допустимым, но неверным вариантом; {r['correct_to_invalid']} перешли в Z" in text
    for r in summary:
        if r['dataset']=='detection_test64':
            check([r['condition'],number(r['positive_macro_F1_IoU50']),number(r['JSON_valid_percent']),r['negative_correct']+'/8'])
        else:
            check([r['dataset'],r['condition'],number(r['valid_choice_percent']),*[r['choice_'+c+'_count'] for c in 'ABCDZ']])
            n=int(r['records']);assert sum(int(r['choice_'+c+'_count']) for c in 'ABCDZ')==n
            assert abs(float(r['valid_choice_percent'])-100*(n-int(r['choice_Z_count']))/n)<1e-9
    for r in load('baselines.csv'):
        if r['rule']=='constant_B':assert f"Постоянный ответ B на {r['dataset']}: **{number(r['accuracy_percent'])}%**" in text
        else:check(['Правило без изображения: рамка [0,0,1000,1000]',number(r['positive_macro_F1_IoU50']),number(r['JSON_valid_percent']),'0/8'])
    for comparison in ('shuffled','text_only','full_frame_rule'):
        expected=f"correct − {comparison}: **{interval(effect['detection_test64','correct_minus_'+comparison])} п.п.**"
        assert expected in text,expected
    with (ORIGINAL/'paired_effects.csv').open() as handle:old=list(csv.DictReader(handle))
    for r in old:
        if r['dataset']!='detection_test64' and r['comparison']=='correct_minus_shuffled':check(['GigaChat '+r['method'],r['dataset'],interval(r)])
    for name in ('RealWorldQA','MMStar'):check(['Qwen2.5-VL-7B NF4',name,interval(effect[name,'correct_minus_shuffled'])])
    analysis=json.loads((BASE/'analysis.json').read_text())
    for condition,d in analysis['detection_diagnostics'].items():
        names=('invalid_JSON_syntax','invalid_schema','invalid_coordinate_range_or_order','wrong_class_no_target_label','correct_class_wrong_coordinates')
        check([condition,*[str(d['counts'].get(k,0)) for k in names]])
    assert analysis['input_counts']['actual_image_assignment_and_GPU_input_verified']==6987
    assert analysis['input_counts']['actual_text_only_rows_verified']==2329
    assert json.loads((BASE/'native_baseline_replay.json').read_text())['status']=='passed'
    probes=json.loads((BASE/'preflight_examples.json').read_text());assert probes['status']=='passed' and len(probes['examples'])==18
    assert len({(p['dataset'],p['condition']) for p in probes['examples']})==9
    for target in re.findall(r'\]\(([^)]+)\)',text):
        if '://' not in target:assert (REPORT.parent/target.split('#')[0]).exists(),target
    receipt=json.loads((BASE/'report_validation.json').read_text())
    assert receipt['status']=='passed' and receipt['records']==6987 and receipt['checked_condition_rows']==9
    assert file_sha(REPORT)==receipt['report_sha256']
    assert file_sha(BASE/'summary.csv')==receipt['summary_csv_sha256']
    assert file_sha(BASE/'paired_effects.csv')==receipt['effects_csv_sha256']
    extension=json.loads((BASE/'execution_extension.json').read_text())
    assert extension['original_protocol_sha256']==receipt['protocol_sha256']
    assert extension['metadata_sha256']==file_sha(BASE/'native_image_metadata.json')
    assert extension['extension_source_sha256']==file_sha(ROOT/'scripts/resume_qwen_image_grounding_v1.py')
    repair=json.loads((BASE/'resize_repair_validation.json').read_text())
    assert repair['status']=='passed' and repair['native_metadata_sha256']==extension['metadata_sha256']
    receipt.update(independent_Markdown_CSV_table_check=True,Markdown_table_rows_checked=checked,
        independent_validator_sha256=file_sha(Path(__file__)),execution_extension_sha256=file_sha(BASE/'execution_extension.json'))
    temp=BASE/'report_validation.json.verify.tmp';temp.write_text(json.dumps(receipt,indent=2)+'\n');temp.replace(BASE/'report_validation.json')
    return checked

if __name__=='__main__':print(json.dumps(dict(status='passed',Markdown_table_rows_checked=verify())))
