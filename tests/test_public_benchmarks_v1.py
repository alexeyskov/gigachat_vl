"""Grouping, positional equivalence, and original benchmark metric scales."""
import copy
from types import SimpleNamespace
import pytest


def toy_model():
    import torch
    from torch import nn
    class Tokenizer:
        def apply_chat_template(self,messages,**kwargs):return 'User:\n'+messages[0]['content']+'\nAssistant:'
        def encode(self,text,**kwargs):return [1]*len(text.split())
    class Cache:
        def get_many(self,paths,encode):return [torch.zeros(3,4) for _ in paths]
    embedding=nn.Embedding(8,4)
    raw=SimpleNamespace(tokenizer=Tokenizer(),cache=Cache(),encode=lambda paths:None,
        base=SimpleNamespace(get_input_embeddings=lambda:embedding,config=SimpleNamespace(max_position_embeddings=4096)),
        args=SimpleNamespace(max_length=4096),projector=nn.Linear(4,4))
    class Model:
        def __init__(self):self.model=raw;self.calls=[]
        def generate_many(self,messages):
            from src.eval.research_final_benchmark_v1 import interleaved_length
            self.calls.append(messages)
            lengths=[interleaved_length(raw,message,{'image.png':3}) for message in messages]
            assert len(set(lengths))==1
            return [dict(prediction=message[-1]['value']) for message in messages]
    return Model()


def test_length_matches_actual_embedding_preparation():
    from src.eval.research_benchmark_model_v1 import prepare_interleaved
    from src.eval.research_final_benchmark_v1 import interleaved_length
    model=toy_model().model
    message=[dict(type='image',value='image.png'),dict(type='text',value='Which color is visible?')]
    actual=prepare_interleaved(model,message,64)
    assert actual['prefill_tokens']==interleaved_length(model,message,{'image.png':3})


def test_stable_equal_length_groups_and_resume():
    import pandas as pd
    from src.eval.research_final_benchmark_v1 import BufferedBenchmarkAdapter
    class Dataset:
        data=pd.DataFrame([dict(index=i,question=q,answer='SECRET-GT') for i,q in enumerate(['a','b c','d','e f','g'])])
        def build_prompt(self,row):return [dict(type='image',value='image.png'),dict(type='text',value=row['question'])]
    dataset=Dataset();model=toy_model();adapter=BufferedBenchmarkAdapter(model,dataset,batch_size=2)
    assert adapter.groups==[[0,2],[4],[1,3]]
    outputs=[adapter.generate(dataset.build_prompt(row)) for _,row in dataset.data.iterrows()]
    assert [x['prediction'] for x in outputs]==list(dataset.data['question'])
    assert len(model.calls)==3 and 'SECRET-GT' not in str(model.calls)
    resumed=BufferedBenchmarkAdapter(toy_model(),dataset,batch_size=2);resumed.seek(1)
    assert resumed.plan==adapter.plan
    assert resumed.generate(dataset.build_prompt(dataset.data.iloc[1]))==outputs[1]


def test_real_additive_bank_batch_preserves_positions_and_decode_cache():
    import torch
    from src.model.research_additive_visual_v1 import AdditiveVisualBank,VisualBranchConfig
    torch.manual_seed(42)
    bank=AdditiveVisualBank(16,VisualBranchConfig(width=8,heads=2,blocks=4,learned_masks=True)).eval()
    with torch.no_grad():bank.up.weight.normal_()
    single=copy.deepcopy(bank)
    states=torch.randn(2,7,16);visual=torch.zeros(2,7,dtype=torch.bool);visual[:,2:4]=True
    valid=torch.ones_like(visual);next_states=torch.randn(2,1,16)
    bank.cache_enabled=True
    with torch.no_grad():
        batch_prefill=bank(states,visual,valid)
        batch_decode=bank(next_states,torch.zeros(2,1,dtype=torch.bool),torch.ones(2,1,dtype=torch.bool))
        for row in range(2):
            single.clear_cache();single.cache_enabled=True
            prefill=single(states[row:row+1],visual[row:row+1],valid[row:row+1])
            decode=single(next_states[row:row+1],torch.zeros(1,1,dtype=torch.bool),torch.ones(1,1,dtype=torch.bool))
            torch.testing.assert_close(batch_prefill[row:row+1],prefill,rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(batch_decode[row:row+1],decode,rtol=1e-5,atol=1e-6)


def test_report_keeps_original_scales():
    from scripts.report_public_benchmarks_v1 import primary_score
    assert primary_score('MMStar',[{'split':'none','Overall':1.0}])==(100.0,100.0)
    assert primary_score('RealWorldQA',[{'split':'none','Overall':.25}])==(25.0,25.0)
    assert primary_score('OCRBench',{'Final Score':864})==(864.,86.4)
    with pytest.raises(ValueError):primary_score('MMStar',[{'Overall':25.0}])


@pytest.mark.skipif(__import__('os').environ.get('BENCHMARK_HARNESS_TESTS')!='1',reason='Optional pinned harness')
def test_worker_writes_group_plan_and_finishes_official_scoring(tmp_path,monkeypatch):
    import json,sys
    import pandas as pd
    from PIL import Image
    from src.eval.vlm_benchmark_runtime_v1 import check_harness
    check_harness()
    from vlmeval.dataset.image_mcq import ImageMCQDataset
    from scripts import run_public_benchmark_model_v1 as worker
    from src.eval import research_final_benchmark_v1 as adapter_module
    image=tmp_path/'image.png';Image.new('RGB',(2,2),(255,0,0)).save(image)
    dataset=ImageMCQDataset.__new__(ImageMCQDataset);dataset.dataset_name='MMStar';dataset.meta_only=True
    dataset.data=pd.DataFrame([dict(index=i,question='Select color.',image_path=str(image),A='red',B='blue',answer='A') for i in range(4)])
    dataset.data_path=str(tmp_path/'source.tsv');dataset.data.to_csv(dataset.data_path,sep='\t',index=False)
    fake=toy_model();fake.model.args.recipe='4q';fake.loading={'checkpoint_sha256':'fixture'}
    fake.generate_many=lambda messages:[dict(prediction='A') for _ in messages]
    monkeypatch.setattr(adapter_module,'FinalCheckpointVLM',lambda *a,**k:fake)
    monkeypatch.setattr(worker,'ROOT',tmp_path);monkeypatch.setattr(worker,'RESULTS',tmp_path/'results')
    monkeypatch.setattr(worker,'DATASETS',{'MMStar':4})
    monkeypatch.setattr(worker,'setup_data',lambda:(lambda name:dataset,None))
    monkeypatch.setattr(worker,'native_replay',lambda *a:None)
    official_run_one=worker.run_one
    monkeypatch.setattr(worker,'run_one',lambda dataset,entry,adapter,output,protocol,**kwargs:
        official_run_one(dataset,entry,adapter,output,dict(protocol,test_fixture=True),**kwargs))
    worker.RESULTS.mkdir();(worker.RESULTS/'data_release.json').write_text(json.dumps({'datasets':{'MMStar':{}}}))
    for directory,names in [('datasets/research/budget18-en-v1',['alignment_train.jsonl','alignment_a1_train.jsonl','sft_multimodal_train.jsonl']),
                            ('datasets/research/detection-v1',['detection_train.jsonl'])]:
        parent=tmp_path/directory;parent.mkdir(parents=True)
        for name in names:(parent/name).write_text('{"image_hashes":[]}\n')
    for name in ('scripts/run_public_benchmark_model_v1.py','src/eval/research_final_benchmark_v1.py',
                 'src/eval/research_benchmark_model_v1.py','src/eval/vlm_benchmark_runtime_v1.py'):
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('fixture source\n')
    run=tmp_path/'run';run.mkdir();(run/'resolved_config.json').write_text('{}')
    output=tmp_path/'output'
    monkeypatch.setattr(sys,'argv',['worker','--run',str(run),'--output',str(output),'--datasets','MMStar'])
    worker.main()
    grouping=json.loads((output/'MMStar/inference_grouping.json').read_text())
    assert grouping['groups']==[[0,1,2,3]]
    summary=json.loads((output/'MMStar/summary.json').read_text())
    assert summary['status']=='completed' and summary['records']==4
    assert summary['metrics']==[{'split':'none','Overall':1.0}]
    assert summary['synthetic_fixture'] and not summary['official_full_score']
