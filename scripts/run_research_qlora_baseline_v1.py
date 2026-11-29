#!/usr/bin/env python3
"""Fresh GPU worker for R6 training, evaluation recovery, or native replay."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True)
    p.add_argument('--mode',choices=('train','evaluate','validate','probe'),default='train')
    p.add_argument('--allow-gpu',action='store_true');args=p.parse_args()
    if not args.allow_gpu:raise ValueError('Explicit --allow-gpu required')
    from src.utils import research_qlora_baseline_v1 as training
    job=training.read(args.job)
    result=training.validate(job) if args.mode=='validate' else training.train(job,evaluate_existing=args.mode=='evaluate',probe=args.mode=='probe')
    print(json.dumps(dict(event='worker_completed',mode=args.mode,result=result),default=str),flush=True)


if __name__=='__main__':main()
