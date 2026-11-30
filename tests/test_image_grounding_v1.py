"""Scientific safeguards for paired image interventions and image-cluster CIs."""
import hashlib,json
from pathlib import Path
import pytest

from scripts.prepare_image_grounding_v1 import derangement
from scripts.run_image_grounding_v1 import intervene,journal
from scripts.report_image_grounding_v1 import paired_effect,frame_rule,detection_diagnostics

def example(index,rgb,tokens=5):
    question='Which object? A: dog B: cat'
    return dict(ordinal=index,index=str(index),source_image_id=str(index),question=question,
        text_sha256=hashlib.sha256(question.encode()).hexdigest(),
        message=[dict(type='image',value=f'{index}.jpg'),dict(type='text',value=question)],
        image=dict(path=f'{index}.jpg',rgb_sha256=rgb,visual_tokens=tokens,size=[640,480]))

def test_derangement_forbids_duplicate_RGB_not_only_equal_indices():
    records=[example(i,rgb) for i,rgb in enumerate(['same','same','other','third'])]
    permutation=derangement(records)
    assert permutation==derangement(records)
    assert sorted(permutation)==list(range(4))
    assert all(records[i]['image']['rgb_sha256']!=records[j]['image']['rgb_sha256'] for i,j in enumerate(permutation))
    with pytest.raises(ValueError,match='No RGB-distinct'):
        derangement([example(i,rgb) for i,rgb in enumerate(['same','same','other'])])

def test_true_text_only_keeps_question_and_avoids_cache_and_visual_tokens():
    import torch
    from types import SimpleNamespace
    from src.eval.research_benchmark_model_v1 import prepare_interleaved
    from tests.test_public_benchmarks_v1 import toy_model
    records=[example(0,'x'),example(1,'y')]
    mapping=[dict(target_ordinal=1),dict(target_ordinal=0)]
    message,image=intervene(records[0],records,mapping,'text_only')
    model=toy_model().model
    def forbidden(*args,**kwargs):raise AssertionError('text_only touched image encoder/cache')
    model.cache.get_many=forbidden
    prepared=prepare_interleaved(model,message,64)
    assert image is None and prepared['visual_token_counts']==[]
    assert not prepared['modality_mask'].any()
    prompt=model.tokenizer.apply_chat_template([dict(role='user',content=records[0]['question'])])
    ids=model.tokenizer.encode(prompt)
    assert torch.equal(prepared['inputs_embeds'][0],model.base.get_input_embeddings()(torch.tensor(ids)))
    shuffled,foreign=intervene(records[0],records,mapping,'shuffled')
    assert foreign['rgb_sha256']=='y' and shuffled[-1]['value']==records[0]['question']

def test_bootstrap_resamples_whole_images_not_individual_questions():
    correct=[1]*100+[0];control=[0]*100+[1]
    clustered=paired_effect(correct,control,['one-image']*100+['another-image'],repetitions=3000)
    independent=paired_effect(correct,control,list(map(str,range(101))),repetitions=3000)
    assert clustered['image_clusters']==2
    assert clustered['ci95_low']==-100 and clustered['ci95_high']==100
    assert independent['ci95_low']>80
    assert clustered['difference_pp']==pytest.approx(100*99/101)

def test_identical_grounding_gains_have_zero_difference_in_differences():
    value=paired_effect([1,0,-1,1],[1,0,-1,1],['a','b','b','c'],repetitions=3000)
    assert value['difference_pp']==value['ci95_low']==value['ci95_high']==0

def test_full_frame_rule_reads_only_question_and_handles_spatial_all_classes():
    assert json.loads(frame_rule('Locate the leftmost teddy bear in the image. Return only JSON.'))==[dict(label='teddy bear',bbox_2d=[0,0,1000,1000])]
    assert json.loads(frame_rule('Detect every object from these categories: cat, person.'))[0]['label']=='person'
    assert json.loads(frame_rule('Locate every train in the image.'))[0]['label']=='train'

def test_journal_recovers_only_torn_tail_and_rejects_changed_identity(tmp_path):
    records=[example(0,'a')];path=tmp_path/'answers.jsonl'
    value=dict(ordinal=0,index='0',protocol_sha256='fixed')
    path.write_bytes((json.dumps(value)+'\n'+ '{"incomplete":').encode())
    assert journal(path,records,'fixed')=={0:value}
    assert path.read_text().endswith('\n')
    assert (tmp_path/'truncated_tail_recovery.json').exists()
    with pytest.raises(ValueError,match='identity/protocol'):journal(path,records,'changed')

def test_detection_diagnostics_distinguish_class_geometry_and_invalid_format():
    from src.eval.research_detection_v1 import score_record
    record=dict(record_id='x',detection=dict(query_kind='class_all',objects=[dict(label='dog',bbox_2d=[0,0,100,100])]))
    records=[dict(index=str(i),record=record) for i in range(3)]
    predictions=['broken JSON',json.dumps([dict(label='cat',bbox_2d=[0,0,100,100])]),json.dumps([dict(label='dog',bbox_2d=[500,500,600,600])])]
    answers=[dict(prediction=p,detection_score=score_record(record,p)) for p in predictions]
    counts=detection_diagnostics(records,answers)['counts']
    assert counts['invalid_JSON_syntax']==counts['wrong_class_no_target_label']==counts['correct_class_wrong_coordinates']==1
