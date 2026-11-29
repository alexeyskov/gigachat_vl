import pytest
import torch
from torch import nn

from src.utils import research_qlora_baseline_v1 as baseline
from scripts.research_qlora_baseline_queue_v1 import build_plan,implementation


def test_R6_has_six_arms_two_encoders_and_unchanged_phase_budget():
    plan=build_plan()
    assert plan['configurations']==6 and len(plan['jobs'])==24
    assert len({job['arm'] for job in plan['jobs']})==6
    assert {job['method'] for job in plan['jobs']}=={'R6'}
    assert {job['vision_key'] for job in plan['jobs']}=={'siglip2','qwen25'}
    for job in plan['jobs'][::4]:
        args=baseline.configure_args(job)
        assert args.recipe=='4q' and args.baseline_method=='R6'
        assert args.batch_size==args.effective_batch_size==64
        assert args.qlora_baseline_execution['added_experts']==0
        module,inference,selection=baseline.backend(args)
    assert not torch.cuda.is_initialized()


def test_reused_engine_is_isolated_and_has_baseline_config_identifiers():
    from src.utils import research_common_pool_training_v1 as original
    engine=baseline.phase_engine()
    assert engine.backend is baseline.backend and engine.audit_trainability is baseline.audit_trainability
    assert engine.configure_args is baseline.configure_args and engine.definition is baseline.definition
    assert 'baseline_phase' in engine.construct.__code__.co_names
    assert 'common_phase' in original.construct.__code__.co_names
    queue=implementation()
    assert queue.BASE==baseline.BASE and queue.build_plan is build_plan
    assert queue.STATE==baseline.BASE/'queue_state.json'


def test_native_smallthinker_experts_and_router_stay_frozen_with_language_lora_gradients():
    from peft import LoraConfig,get_peft_model
    from src.model.smallthinker import SmallThinkerConfig,SmallThinkerForCausalLM
    cfg=SmallThinkerConfig(vocab_size=32,hidden_size=8,num_hidden_layers=1,num_attention_heads=2,
        num_key_value_heads=1,head_dim=4,moe_ffn_hidden_size=12,moe_num_primary_experts=4,
        moe_num_active_primary_experts=2)
    native=SmallThinkerForCausalLM(cfg)
    llm=get_peft_model(native,LoraConfig(task_type='CAUSAL_LM',r=2,lora_alpha=4,target_modules=['q_proj','v_proj']))
    model=nn.Module();model.llm=llm;model.base=llm.get_base_model();model.wrappers=[]
    groups=baseline.audit_trainability(model)
    assert groups['new_experts']==groups['router']==0 and groups['llm_lora']>0
    loss=llm(inputs_embeds=torch.randn(1,6,8),attention_mask=torch.ones(1,6,dtype=torch.long),labels=torch.ones(1,6,dtype=torch.long),use_cache=False).loss
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in llm.named_parameters() if 'lora_B' in n)
    for module in native.modules():
        if module.__class__.__name__=='SmallThinkerMoeBlock':
            assert len(module.experts)==4 and module.primary_router.weight.grad is None
    model.projector=nn.Linear(8,8)
    with pytest.raises(ValueError,match='allows only'):
        baseline.audit_trainability(model)


def test_monitor_R6_overrides_completed_R4_R5(tmp_path,monkeypatch):
    from scripts import monitor_research_additive_v1 as monitor
    monkeypatch.setattr(monitor,'ROOT',tmp_path)
    run=tmp_path/'runs/research/qlora_baseline_v1/small__sig__R6/SFT1';run.mkdir(parents=True)
    (run/'metrics.jsonl').write_text('{"event":"train","step":2,"total_steps":56}\n')
    state=dict(status='running',active_job='small__sig__R6__SFT1',jobs={'small__sig__R6__SFT1':dict(status='train')})
    active=monitor.active_phase(dict(status='completed'),{},dict(status='completed'),dict(status='completed'),state)
    assert active['phase']=='R6' and active['progress']['step']==2
