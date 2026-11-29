#!/usr/bin/env python3
"""Six R6 configurations using the pinned, isolated phase/retention controller."""
import os,sys,types
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.utils import research_qlora_baseline_v1 as training
from src.utils import research_additive_runner_v1 as core


def build_plan():
    jobs=[]
    for model,repo in core.MODELS.items():
        for vision,encoder in core.VISIONS.items():
            arm=f'{model}__{vision}__R6__qlora_v1'
            source=ROOT/f'runs/research/additive_visual_v1/projectors/{model}__{vision}.pt'
            for phase in training.PHASES:
                output=training.BASE/arm/phase
                jobs.append(dict(id=arm+'__'+phase,arm=arm,phase=phase,model_key=model,model=repo,
                    vision_key=vision,vision=encoder,method='R6',output=str(output),source_checkpoint=str(source)))
                source=output/'last/state.pt'
    return dict(name='R6_native_MoE_QLoRA_v1',configurations=6,phase_jobs=24,execution=training.definition(),jobs=jobs,
        initialization='fresh pinned NF4 LLM and language LoRA, proven frozen caption MLP only',
        old24_weights='protected outside R6 subtree; paper exports remain available')


def implementation():
    if training.sha(ROOT/training.QUEUE)!=training.QUEUE_SHA:raise ValueError('Shared queue source differs')
    text=(ROOT/training.QUEUE).read_text()
    replacements={'research_common_pool_training_v1':'research_qlora_baseline_v1',
        'common_pool_plan_v1.json':'qlora_baseline_plan_v1.json',
        'run_research_common_pool_v1.py':'run_research_qlora_baseline_v1.py',
        'RESEARCH_COMMON_POOL_STATUS.md':'RESEARCH_R6_STATUS.md',
        'RESEARCH_COMMON_POOL_STATUS.md.tmp':'RESEARCH_R6_STATUS.md.tmp',
        "ROOT/'research_results/common_pool_v1'":"ROOT/'research_results/qlora_baseline_v1'",
        "ROOT/'logs/research/common_pool_v1'":"ROOT/'logs/research/qlora_baseline_v1'",'R4/R5: общий пул экспертов':'R6: исходная MoE и языковые QLoRA-адаптеры'}
    for original,replacement in replacements.items():text=text.replace(original,replacement)
    module=types.ModuleType('_R6_shared_queue_v1');module.__file__=str(ROOT/training.QUEUE)
    sys.modules[module.__name__]=module;exec(compile(text,module.__file__,'exec'),module.__dict__)
    module.build_plan=build_plan
    return module


if __name__=='__main__':implementation().main()
