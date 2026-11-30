#!/usr/bin/env python3
"""Supervisor-owned inference queue: two QLoRA workers; full R2 exclusive."""
from __future__ import annotations
import fcntl,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_image_grounding_v1 import BASE,read,atomic,sha

def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    lock=(ROOT/'runs/research/budget18_queue_state_v1.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    environment=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUNBUFFERED='1')
    methods=[j['method'] for j in read(BASE/'protocol.json')['models']]
    state=read(BASE/'queue_state.json') if (BASE/'queue_state.json').exists() else dict(started_unix=time.time(),jobs={})
    # If only the controller was killed, let its orphan GPU workers finish.
    # Never launch duplicate writers into a live condition journal on restart.
    while True:
        current=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
        if not current.stdout.strip():break
        atomic(BASE/'queue_state.json',dict(state,status='waiting_for_existing_GPU_workers',updated_unix=time.time()))
        time.sleep(10)
    commands=[]
    for probe in (True,False):
        for method in methods:
            commands.append('CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 '+' '.join([sys.executable,'-u','scripts/run_image_grounding_v1.py','--method',method,*(['--probe-only'] if probe else [])]))
    (BASE/'commands.sh').write_text('#!/usr/bin/env bash\n# Run from /workspace/gigachat_vl; use the queue to enforce GPU admission.\n# Preparation: CUDA_VISIBLE_DEVICES=\'\' /tmp/research_benchmark_venv/bin/python scripts/prepare_image_grounding_v1.py\n# CUDA_VISIBLE_DEVICES=\'\' /tmp/research_benchmark_venv/bin/python scripts/run_image_grounding_queue_v1.py\n# Individual resumable commands (R5/R6 may run together; R2 exclusive):\n'+'\n'.join(commands)+'\n# Final analysis:\nCUDA_VISIBLE_DEVICES=\'\' /tmp/research_benchmark_venv/bin/python scripts/report_image_grounding_v1.py\n')
    for group in ([m for m in ('R5','R6') if m in methods],[m for m in ('R2',) if m in methods]):
        if not group:continue
        for probe in (True,False):
            running={}
            for method in group:
                phase=method+('_probe' if probe else '_full')
                if state['jobs'].get(phase,{}).get('status')=='completed':continue
                completed=BASE/'models'/method/'completed.json'
                if not probe and completed.exists() and read(completed).get('protocol_sha256')==sha(BASE/'protocol.json'):
                    state['jobs'][phase]=dict(status='completed',reused_completed_model=True)
                    continue
                command=[sys.executable,'-u',str(ROOT/'scripts/run_image_grounding_v1.py'),'--method',method]
                if probe:command.append('--probe-only')
                log_path=ROOT/'logs/research/image_grounding_v1'/f'{phase}.log';log_path.parent.mkdir(parents=True,exist_ok=True)
                log=log_path.open('a');process=subprocess.Popen(command,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
                running[phase]=(process,log)
                state['jobs'][phase]=dict(status='running',pid=process.pid,command=command,log=str(log_path),started_unix=time.time())
                atomic(BASE/'queue_state.json',dict(state,status='running',updated_unix=time.time()))
                if len(running)==1 and len(group)>1:time.sleep(10)
            while running:
                for phase,(process,log) in list(running.items()):
                    if process.poll() is None:continue
                    log.close();state['jobs'][phase].update(status='completed' if process.returncode==0 else 'failed',returncode=process.returncode,finished_unix=time.time())
                    del running[phase]
                atomic(BASE/'queue_state.json',dict(state,status='running',updated_unix=time.time()))
                if running:time.sleep(10)
            failed=[p for p,v in state['jobs'].items() if v['status']=='failed']
            if failed:
                atomic(BASE/'queue_state.json',dict(state,status='requires_repair',failed=failed));raise RuntimeError('Worker failed; preserve outputs and repair: '+str(failed))
    atomic(BASE/'queue_state.json',dict(state,status='inference_completed',updated_unix=time.time()))
    analysis=ROOT/'scripts/report_image_grounding_v1.py'
    while not analysis.exists():time.sleep(10)
    subprocess.run([sys.executable,str(analysis)],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
    atomic(BASE/'queue_state.json',dict(state,status='completed',updated_unix=time.time()))

if __name__=='__main__':main()
