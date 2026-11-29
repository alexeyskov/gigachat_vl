#!/usr/bin/env python3
"""Download the three complete, pinned VLMEvalKit public benchmark datasets."""
from __future__ import annotations
import hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.eval.vlm_benchmark_runtime_v1 import DataBudget,atomic,check_harness,sha

DATA=ROOT/'datasets/benchmarks/public_v1'
RESULTS=ROOT/'research_results/public_benchmarks_v1'
DATASETS={'RealWorldQA':765,'MMStar':1500,'OCRBench':1000}
MD5={'RealWorldQA':'4de008f55dc4fd008ca9e15321dc44b7','MMStar':'e1ecd2140806c1b1bbf54b43372efb9e','OCRBench':'e953d98a987cc6e26ef717b61260b778'}
MIRRORS={
    'RealWorldQA':['https://huggingface.co/datasets/uclanlp/OpenVLHarness-Evaluation-Datasets/resolve/112b13bb35ae8c792b4252395a569711573ff09c/RealWorldQA.tsv'],
    'MMStar':['https://huggingface.co/datasets/mm-eval/VLMEvalKit/resolve/8de7b5b9238cdc5384f4ca602a20feae990f44b5/MMStar.tsv',
              'https://huggingface.co/datasets/Lin-Chen/MMStar/resolve/bc98d668301da7b14f648724866e57302778ab27/MMStar.tsv'],
    'OCRBench':['https://huggingface.co/datasets/mm-eval/VLMEvalKit/resolve/8de7b5b9238cdc5384f4ca602a20feae990f44b5/OCRBench.tsv'],
}


def setup_data():
    os.environ['LMUData']=str(DATA)
    budget=DataBudget(DATA,maximum_gib=12,reserve_gib=32)
    builder=check_harness()
    import vlmeval.dataset.image_base as image_base
    def download(url,filename=None):
        name=Path(filename).stem
        if name not in MD5:raise ValueError('Unexpected dataset download')
        failures=[]
        for source in [url,*MIRRORS[name]]:
            try:
                result=budget.download(source,filename)
                digest=hashlib.md5()
                with Path(result).open('rb') as handle:
                    for chunk in iter(lambda:handle.read(8*2**20),b''):digest.update(chunk)
                if digest.hexdigest()!=MD5[name]:
                    Path(result).unlink()
                    raise ValueError('Mirror bytes differ from pinned official MD5')
                atomic(RESULTS/(name+'.download.json'),dict(original_url=url,download_url=source,
                    md5=digest.hexdigest(),sha256=sha(result),tls_verification=True))
                return result
            except Exception as exc:
                failures.append(dict(url=source,error=type(exc).__name__,message=str(exc)[:300]))
                print(json.dumps(dict(event='download_source_failed',**failures[-1])),flush=True)
        raise RuntimeError('No byte-identical verified dataset source: '+str(failures))
    image_base.download_file=download
    return builder,budget


def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    builder,budget=setup_data()
    receipt={}
    for name,expected in DATASETS.items():
        print(json.dumps(dict(event='dataset_prepare',dataset=name)),flush=True)
        dataset=builder(name)
        if len(dataset.data)!=expected:raise ValueError('Unexpected complete dataset length: '+name)
        receipt[name]=dict(records=len(dataset.data),source_sha256=sha(dataset.data_path),
            source_url=dataset.DATASET_URL[name],data_path=str(dataset.data_path))
        atomic(RESULTS/'data_release.json',dict(status='preparing',datasets=receipt,updated_unix=time.time()))
        print(json.dumps(dict(event='dataset_ready',dataset=name,records=expected,**budget.ensure())),flush=True)
        del dataset
    atomic(RESULTS/'data_release.json',dict(status='ready',datasets=receipt,updated_unix=time.time()))


if __name__=='__main__':main()
