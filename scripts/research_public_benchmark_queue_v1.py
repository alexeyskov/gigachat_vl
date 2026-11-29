#!/usr/bin/env python3
"""Bounded GPU queue: two QLoRA evaluations, or one exclusive full R2."""
from __future__ import annotations
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.report_public_benchmarks_v1 import report,atomic,BASE,PLAN,COUNTS
SOURCES=('scripts/run_public_benchmark_model_v1.py','src/eval/research_final_benchmark_v1.py',
         'src/eval/research_benchmark_model_v1.py','src/eval/vlm_benchmark_runtime_v1.py')


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_plan():
    rows=read(ROOT/'exports/paper_v2/metrics/reports/all_final_metrics.json')['rows']
    if len(rows)!=30:raise ValueError('All30 final variants required')
    priority={('R6','siglip2'):0,('R1','siglip2'):1,('R4','qwen25'):2,('R2','siglip2'):3,
              ('R3','siglip2'):4,('R6','qwen25'):5,('R5','qwen25'):6,('R1','qwen25'):7,
              ('R2','qwen25'):8,('R3','qwen25'):9}
    order={'smallthinker4':0,'lfm25':1,'giga31':2}
    rows.sort(key=lambda row:(order[row['model']],priority[(row['method'],row['vision'])]))
    jobs=[]
    for row in rows:
        identifier=f"{row['model']}__{row['vision']}__{row['method']}"
        jobs.append(dict(id=identifier,model=row['model'],vision=row['vision'],method=row['method'],
            run=row['run'],checkpoint_sha256=row['checkpoint_sha256'],output=str(BASE/'models'/identifier)))
    return dict(name='public_full_three_v1',models=30,evaluations=90,predictions=97950,
        datasets=[dict(name=name,records=count) for name,count in COUNTS.items()],
        generation=dict(do_sample=False,max_new_tokens=64,max_context=4096,maximum_batch=8,
            grouping='exact unpadded prefill length; no changes to frozen models'),
        source_sha256={name:sha(ROOT/name) for name in SOURCES},
        checkpoint_policy='Read existing proof-bound final best; never train or create new weights',jobs=jobs)


def verified(job):
    output=Path(job['output'])
    if not (output/'completed.json').exists():return False
    loading=read(output/'native_loading_and_replay.json')
    if loading['status']!='passed' or loading['checkpoint_sha256']!=job['checkpoint_sha256']:
        raise ValueError('Public model loading proof differs')
    for name,total in COUNTS.items():
        summary=read(output/name/'summary.json')
        if (summary['status']!='completed' or summary['records']!=total or
            not summary['official_full_score'] or summary['diagnostic_subset']):return False
    return True


def gpu_busy():
    value=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
        capture_output=True,text=True,check=True)
    return bool(value.stdout.strip())


def first_running():
    value=subprocess.run(['supervisorctl','status','research-public-benchmark-first-v1'],capture_output=True,text=True)
    return ' RUNNING ' in value.stdout or ' STARTING ' in value.stdout


def process_running(pid,output):
    try:
        directory=Path('/proc')/str(pid)
        if (directory/'stat').read_text().split()[2]=='Z':return False
        command=(directory/'cmdline').read_bytes().decode().split('\0')
        return any('run_public_benchmark_model_v1.py' in x for x in command) and output in command
    except (OSError,ValueError):return False


def secondary_headroom():
    gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    if int(gpu.stdout.strip().splitlines()[0])<36*1024:return False
    root=Path('/sys/fs/cgroup')
    try:
        maximum=(root/'memory.max').read_text().strip()
        if maximum!='max' and int(maximum)-int((root/'memory.current').read_text())<32*2**30:return False
    except OSError:return False
    return True


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    BASE.mkdir(parents=True,exist_ok=True)
    if not PLAN.exists():atomic(PLAN,build_plan())
    plan=read(PLAN)
    for name,digest in plan['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Frozen public inference source changed: '+name)
    if args.prepare:
        report();print(json.dumps(dict(status='prepared',models=len(plan['jobs']),predictions=plan['predictions'])));return
    lock=(ROOT/'runs/research/budget18_queue_state_v1.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    state_path=BASE/'queue_state.json'
    state=read(state_path) if state_path.exists() else dict(status='running',jobs={},started_unix=time.time())
    state['status']='running'
    def heartbeat():
        state['updated_unix']=time.time();atomic(state_path,state);report()
    running={}
    jobs={job['id']:job for job in plan['jobs']}
    for job in plan['jobs']:
        item=state['jobs'].setdefault(job['id'],dict(status='pending',attempts=0))
        if verified(job):item['status']='completed';continue
        first=job==plan['jobs'][0] and first_running()
        adopted=item.get('pid') and process_running(item['pid'],job['output'])
        if first or adopted:
            item['status']='running_existing_supervisor_worker' if first else 'running_adopted_worker'
            running[job['id']]=dict(process=None,log=None,first=first,pid=item.get('pid'))
        elif item['attempts']>=3:item['status']='failed'
        else:item['status']='pending'
    state['concurrency']=dict(maximum_QLoRA_workers=2,R2_exclusive=True,secondary_GPU_free_GiB_required=36,host_headroom_GiB_required=32)
    while True:
        for identifier,worker in list(running.items()):
            job=jobs[identifier];item=state['jobs'][identifier]
            process=worker['process']
            alive=(process.poll() is None if process is not None else
                   first_running() if worker['first'] else process_running(worker['pid'],job['output']))
            if alive:continue
            if worker['log']:worker['log'].close()
            item['returncode']=process.returncode if process is not None else (0 if verified(job) else -1)
            if verified(job):item.update(status='completed',completed_unix=time.time())
            else:
                if process is None:item['attempts']+=1
                item.update(status='failed' if item['attempts']>=3 else 'pending',failed_unix=time.time())
            del running[identifier]
        pending=[job for job in plan['jobs'] if state['jobs'][job['id']]['status']=='pending']
        if not pending and not running:break
        while pending and len(running)<2:
            if any(jobs[identifier]['method']=='R2' for identifier in running):break
            family=pending[0]['model']
            eligible=[job for job in pending if job['model']==family and (not running or job['method']!='R2')]
            if not eligible:break
            job=eligible[0]
            if not running and gpu_busy():break
            if running and not secondary_headroom():break
            for name,digest in plan['source_sha256'].items():
                if sha(ROOT/name)!=digest:raise ValueError('Inference source changed during queue: '+name)
            item=state['jobs'][job['id']]
            item['attempts']+=1;item.update(status='running',started_unix=time.time())
            directory=ROOT/'logs/research/public_benchmarks_v1';directory.mkdir(parents=True,exist_ok=True)
            log=(directory/(job['id']+'.log')).open('a')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            process=subprocess.Popen(['/tmp/research_benchmark_venv/bin/python','-u',
                str(ROOT/'scripts/run_public_benchmark_model_v1.py'),'--run',str(ROOT/job['run']),
                '--output',job['output']],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            item['pid']=process.pid
            running[job['id']]=dict(process=process,log=log,first=False,pid=process.pid)
            pending.remove(job)
            if job['method']=='R2':break
        state['active_jobs']=list(running)
        state['active_job']=', '.join(running) or 'waiting_for_GPU'
        heartbeat();time.sleep(20)
    state.update(status='completed' if all(item['status']=='completed' for item in state['jobs'].values()) else 'completed_with_failures',active_job=None,completed_unix=time.time())
    heartbeat()


if __name__=='__main__':main()
