#!/usr/bin/env python3
"""After the GPU queue, independently rescore answers and refresh sync bundles."""
from __future__ import annotations
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.report_public_benchmarks_v1 import BASE,PLAN,atomic,report


def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    plan_sha=hashlib.sha256(PLAN.read_bytes()).hexdigest()
    receipt=BASE/'finalization.json'
    if receipt.exists():
        previous=json.loads(receipt.read_text())
        if previous.get('status')=='completed' and previous.get('plan_sha256')==plan_sha:return
    while True:
        state=BASE/'queue_state.json'
        value=json.loads(state.read_text()) if state.exists() else {}
        if value.get('status') in ('completed','completed_with_failures'):break
        time.sleep(20)
    metrics=report()
    commands=[
        ['/venv/main/bin/python','-S','scripts/prepare_paper_export_v2.py','--profile','metrics'],
        ['/tmp/research_benchmark_venv/bin/python','scripts/recompute_public_benchmark_metrics_v1.py',
         '--bundle','exports/paper_v2/metrics','--output',str(BASE/'recomputed_metrics')],
        ['/venv/main/bin/python','-S','scripts/prepare_paper_export_v2.py','--profile','metrics'],
        ['/venv/main/bin/python','-S','scripts/prepare_paper_export_v2.py','--profile','all-final'],
    ]
    for command in commands:
        print(json.dumps(dict(event='public_finalization',command=command)),flush=True)
        result=subprocess.run(command,cwd=ROOT)
        if result.returncode:
            atomic(receipt,dict(status='failed',plan_sha256=plan_sha,action=command,returncode=result.returncode,
                                inference_repeated=False))
            raise RuntimeError('CPU benchmark finalization failed; original predictions retained')
    validation=json.loads((BASE/'recomputed_metrics/validation.json').read_text())
    atomic(receipt,dict(status='completed',plan_sha256=plan_sha,
        benchmark_queue_status=value['status'],completed_evaluations=metrics['completed_evaluations'],
        planned_evaluations=90,recomputed_evaluations=validation['completed_evaluations'],
        independent_CPU_rescore=validation['status'],GPU_used=False,inference_repeated=False,
        completed_unix=time.time()))
    subprocess.run(commands[-2],cwd=ROOT,check=True);subprocess.run(commands[-1],cwd=ROOT,check=True)


if __name__=='__main__':main()
