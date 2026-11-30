#!/usr/bin/env python3
"""Independently check the published Markdown tables against saved CSV files."""
from __future__ import annotations
import csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'research_results/image_grounding_v1'
REPORT=ROOT/'research_results/IMAGE_GROUNDING_RESULTS.md'

def verify():
    def csv_rows(name):
        with (BASE/name).open() as handle:return list(csv.DictReader(handle))
    def number(value):return format(float(value),'.2f')
    def interval(row):return number(row['difference_pp'])+' ['+number(row['ci95_low'])+'; '+number(row['ci95_high'])+']'
    text=REPORT.read_text();lines=text.splitlines()
    summary=csv_rows('summary.csv');effects=csv_rows('paired_effects.csv');changes=csv_rows('answer_changes.csv')
    table={(r['method'],r['dataset'],r['condition']):r for r in summary}
    effects={(r['method'],r['dataset'],r['comparison']):r for r in effects}
    checked=0
    for method in ('R2','R5','R6'):
        for name in ('RealWorldQA','MMStar'):
            keys=[(method,name,c) for c in ('correct','shuffled','text_only')]
            if not all(k in table for k in keys):continue
            cells=[name,method,*[number(table[k]['accuracy_percent']) for k in keys],
                *[interval(effects[method,name,'correct_minus_'+c]) for c in ('shuffled','text_only')]]
            expected='| '+' | '.join(cells)+' |'
            assert lines.count(expected)==1,expected
            checked+=1
    for row in summary:
        if row['dataset']=='detection_test64':
            cells=[row['method'],row['condition'],number(row['positive_macro_F1_IoU50']),number(row['JSON_valid_percent']),row['negative_correct']+'/'+row['negative_queries']]
        else:
            cells=[row['dataset'],row['method'],row['condition'],number(row['valid_choice_percent']),*[row['choice_'+c+'_count'] for c in 'ABCDZ']]
            assert sum(int(row['choice_'+c+'_count']) for c in 'ABCDZ')==int(row['records'])
        expected='| '+' | '.join(cells)+' |'
        assert lines.count(expected)==1,expected
        checked+=1
    for row in changes:
        expected='| '+' | '.join([row['dataset'],row['method'],row['control'],number(row['changed_choice_percent']),row['correct_to_wrong'],row['wrong_to_correct']])+' |'
        assert lines.count(expected)==1,expected
        effect=effects[row['method'],row['dataset'],'correct_minus_'+row['control']]
        n=int(table[row['method'],row['dataset'],'correct']['records'])
        assert abs(float(effect['difference_pp'])-100*(int(row['correct_to_wrong'])-int(row['wrong_to_correct']))/n)<1e-9
        checked+=1
    for method in ('R2','R5','R6'):
        if all((method,'detection_test64','correct_minus_'+c) in effects for c in ('shuffled','text_only','full_frame_rule')):
            cells=[method,*[interval(effects[method,'detection_test64','correct_minus_'+c]) for c in ('shuffled','text_only','full_frame_rule')]]
            expected='| '+' | '.join(cells)+' |'
            assert lines.count(expected)==1,expected
            checked+=1
    for row in csv_rows('baselines.csv'):
        if row['rule']=='constant_B':
            expected=f"Постоянный ответ **B** на {row['dataset']}: **{row['correct_count']}/{row['records']} = {number(row['accuracy_percent'])}%**"
            assert expected in text,expected
        else:
            cells=['Правило без изображения','рамка [0,0,1000,1000]',number(row['positive_macro_F1_IoU50']),number(row['JSON_valid_percent']),row['negative_correct']+'/'+row['negative_queries']]
            expected='| '+' | '.join(cells)+' |'
            assert lines.count(expected)==1,expected
        checked+=1
    for row in csv_rows('R5_R6_comparison.csv'):
        suffix=row['comparison'].removeprefix('R5_minus_R6_')
        expected=(f"Основная проверка R5 против R6 на RealWorldQA: разность выигрышей от правильной картинки **{interval(row)} п.п.**" if suffix=='grounding_gain' else f"- R5 − R6 в условии `{suffix}`: **{interval(row)} п.п.**")
        assert expected in text,expected
        checked+=1
    receipt=json.loads((BASE/'report_validation.json').read_text())
    assert hashlib.sha256(REPORT.read_bytes()).hexdigest()==receipt['report_sha256']
    for name,key in (('summary.csv','summary_csv_sha256'),('paired_effects.csv','effects_csv_sha256')):
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==receipt[key]
    assert len(summary)==receipt['checked_condition_rows']
    if receipt['status']=='passed':
        assert not receipt['missing'] and len(summary)==27
        assert sum(int(row['records']) for row in summary)==20961
        inputs=json.loads((BASE/'input_integrity_validation.json').read_text())
        assert inputs['status']=='passed' and inputs['counts']['rows_matching_frozen_image_assignment']==20961
        assert inputs['counts']['true_text_only_rows']==6987
    receipt.update(independent_Markdown_CSV_table_check=True,Markdown_table_rows_checked=checked,
        independent_validator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    temp=BASE/'report_validation.json.verify.tmp';temp.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n');temp.replace(BASE/'report_validation.json')
    return checked

if __name__=='__main__':print(json.dumps(dict(status='passed',Markdown_table_rows_checked=verify())))
