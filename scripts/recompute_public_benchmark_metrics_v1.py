#!/usr/bin/env python3
"""Recompute saved public benchmark scores on CPU, without images or model weights."""
from __future__ import annotations
import argparse,json,os,shutil,sys,tempfile
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.eval.vlm_benchmark_runtime_v1 import check_harness,choose,evaluate_official,json_metrics,sha
COUNTS={'RealWorldQA':765,'MMStar':1500,'OCRBench':1000}


def same(actual,expected):
    if isinstance(actual,(int,float)) and isinstance(expected,(int,float)):
        return abs(actual-expected)<1e-10
    if isinstance(actual,dict) and isinstance(expected,dict):
        return set(actual)==set(expected) and all(same(actual[k],expected[k]) for k in actual)
    if isinstance(actual,list) and isinstance(expected,list):
        return len(actual)==len(expected) and all(same(a,b) for a,b in zip(actual,expected,strict=True))
    return actual==expected


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    bundle=args.bundle.resolve(strict=True)
    data=bundle/'research_results/public_benchmarks_v1'
    metrics=json.loads((data/'current_metrics.json').read_text())
    check_harness()
    from vlmeval.dataset.image_mcq import ImageMCQDataset
    from vlmeval.dataset.image_vqa import OCRBench
    from vlmeval.smp import load
    receipts=[]
    with tempfile.TemporaryDirectory(prefix='public-benchmark-rescore-') as temporary:
        for row in metrics['rows']:
            for name,item in row['benchmarks'].items():
                if item['status']!='completed':continue
                directory=(bundle/item['summary']).parent
                summary=json.loads((directory/'summary.json').read_text())
                if (summary['records']!=COUNTS[name] or not summary['official_full_score'] or
                    summary.get('diagnostic_subset') or summary.get('synthetic_fixture')):
                    raise ValueError('A complete real public benchmark score is required')
                if sha(directory/'predictions.jsonl')!=summary['predictions_sha256']:
                    raise ValueError('Saved public answers changed')
                destination=Path(temporary)/row['id']/name
                destination.mkdir(parents=True)
                prediction_file=destination/'predictions.xlsx';shutil.copy2(directory/'predictions.xlsx',prediction_file)
                dataset_class=OCRBench if name=='OCRBench' else ImageMCQDataset
                dataset=dataset_class.__new__(dataset_class);dataset.dataset_name=name
                dataset.data=load(str(prediction_file));dataset.meta_only=True
                if len(dataset.data)!=COUNTS[name]:raise ValueError('Official scorer table is incomplete')
                recomputed=json_metrics(evaluate_official(dataset,prediction_file,choose(names=[name])[0],judge_workers=1))
                if not same(recomputed,summary['metrics']):
                    raise ValueError('Official public metric recomputation differs: '+row['id']+'/'+name)
                receipts.append(dict(id=row['id'],dataset=name,records=COUNTS[name],status='matched',metrics=recomputed))
    result=dict(status='all_completed_public_scores_recomputed_and_matched' if receipts else 'no_completed_public_scores_yet',
        completed_evaluations=len(receipts),planned_evaluations=90,GPU_used=False,model_weights_loaded=False,rows=receipts)
    output=args.output or bundle/'recomputed_public_metrics'
    output.mkdir(parents=True,exist_ok=True)
    (output/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('status','completed_evaluations','planned_evaluations','GPU_used','model_weights_loaded')}))


if __name__=='__main__':main()
