"""R6: native unchanged MoE, frozen encoders/projector, language QLoRA only."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import types

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/research/qlora_baseline_v1'
OLD=ROOT/'datasets/research/budget18-en-v1';DET=ROOT/'datasets/research/detection-v1'
PHASES=('A1','SFT1','SFT2','DET')
ENGINE='src/utils/research_common_pool_training_v1.py'
ENGINE_SHA='16767fdee111735370ec7e7e130ea7afdbd5d2022127a5c9dfcf5a4dc5e36826'
QUEUE='scripts/research_common_pool_queue_v1.py'
QUEUE_SHA='fce41895b569d96411463cf7eb71760224f7f7be1aef66125c23d63543d04f6e'
SOURCES=('src/utils/research_qlora_baseline_v1.py','scripts/run_research_qlora_baseline_v1.py',
         'scripts/research_qlora_baseline_queue_v1.py')
_ENGINE=None


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        while chunk:=handle.read(8*2**20):h.update(chunk)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def definition():
    from src.utils import research_stock_determinism as stock
    from src.utils import research_detection_training_v1 as detection
    if sha(ROOT/ENGINE)!=ENGINE_SHA or sha(ROOT/QUEUE)!=QUEUE_SHA:
        raise ValueError('Pinned shared phase engine/queue changed')
    return dict(name='R6_native_MoE_QLoRA_baseline_v1',seed=42,methods=['R6'],encoders=['siglip2','qwen25'],
        architecture='native LLM MoE experts and routers unchanged; visual feature tokens inserted through retained MLP',
        added_experts=0,added_visual_blocks=0,router_adapters=0,router_trainable=False,
        language='frozen NF4 base; only rank16 alpha32 dropout0.05 language LoRA trainable',
        vision_and_projector='frozen; proven caption-aligned MLP reused, original BF16 feature caches reused',
        phases=dict(A1=dict(records=256,steps=4,trainable='language LoRA caption warmup; no new expert parameters'),
                    SFT1=dict(records=3529,steps=56),SFT2=dict(records=3529,steps=56,shuffle_seed=43,lr_scale=.5),
                    DET=dict(records=3529,steps=56,detection=450,multimodal_replay=2550,text=529)),
        objective='caption token CE; then .85MM+.15text; final .15OD+.70MM+.15text; global stream token denominators',
        checkpoint_policy='one model-only final best/last per phase; consumed phase retired after independent successor proof',
        numerical_profile=stock.definition(),detection_execution=detection.definition(),
        source_sha256={p:sha(ROOT/p) for p in SOURCES},
        shared_engine_sha256={ENGINE:ENGINE_SHA,QUEUE:QUEUE_SHA},
        private_engine_renaming='execution/config identifiers only; unchanged training, checkpoint and replay algorithms',
        legacy_release_sha256=sha(OLD/'release.json'))


def configure_args(job):
    from src.utils import research_stock_determinism as stock
    from src.utils import research_additive_runner_v1 as core
    stock.bootstrap_environment()
    phase=job['phase'];vision=job['vision']
    if phase not in PHASES or job['method']!='R6' or vision not in core.VISIONS.values() or job['model'] not in core.MODELS.values():
        raise ValueError('Unexpected R6 configuration')
    raw=stock._clone('scripts/run_research_stage.py')
    manifest=OLD/'alignment_a1_train.jsonl' if phase=='A1' else (DET if phase=='DET' else OLD)/'sft_multimodal_train.jsonl'
    flags=['--model',job['model'],'--vision',vision,'--stage','A1' if phase=='A1' else 'SFT','--recipe','4q',
        '--manifest',str(manifest),'--validation',str(OLD/('alignment_validation.jsonl' if phase=='A1' else 'sft_validation.jsonl')),
        '--initial-checkpoint',job['source_checkpoint'],'--output',job['output'],'--seed','42','--epochs','1',
        '--batch-size','64','--effective-batch-size','64','--max-length','4096','--eval-every','10000','--reserve-gb','32']
    if phase!='A1':flags+=['--text-manifest',str((DET if phase=='DET' else OLD)/'text_train.jsonl'),
                          '--text-fraction','.15','--text-loss-weight','.15','--selection-metric','group_macro']
    if vision==core.VISIONS['qwen25']:flags+=['--vision-preprocessing-profile','qwen_native_bounded_729']
    args=raw.parse_args(flags);raw.validate_args(args)
    args.qlora_baseline_execution=definition();args.baseline_method='R6';args.baseline_phase=phase
    args.prompt_schema_version=2
    if vision==core.VISIONS['qwen25']:
        from src.utils.research_resource_vision_v3 import derived
        derived.configure_args(args,derived.resolve_derived_vision(vision,preprocessing_profile='qwen_native_bounded_729'))
    return args


def audit_trainability(model):
    import torch
    from src.model.research_moe import iter_research_moe
    if model.wrappers or any(iter_research_moe(model.base)):
        raise ValueError('R6 must not install research expert/router wrappers')
    count=0
    for name,parameter in model.named_parameters():
        if not parameter.requires_grad:continue
        if 'lora_' not in name or 'router' in name or parameter.dtype!=torch.float32:
            raise ValueError('R6 allows only FP32 language LoRA masters: '+name)
        count+=parameter.numel()
    if not count:raise ValueError('Language QLoRA parameters missing')
    return dict(new_experts=0,router=0,llm_lora=count)


def backend(args):
    from src.utils import research_stock_determinism as stock
    from src.utils import research_additive_runner_v1 as core
    proxy=types.ModuleType('_R6_native_runner_proxy')
    inference=stock._clone('src/eval/research_inference.py',{'scripts.run_research_stage':proxy})
    selection=stock._clone('src/eval/research_selection.py',{'src.eval.research_inference':inference})
    dependencies={'src.eval.research_selection':selection}
    if args.model==core.MODELS['giga31']:
        from src.model.research_giga_loading_v2 import ScopedPEFT,install_loader
        dependencies['peft']=ScopedPEFT()
    module=stock._clone('scripts/run_research_stage.py',dependencies)
    if args.model==core.MODELS['giga31']:install_loader(module)
    if args.model==core.MODELS['smallthinker4']:
        from src.utils.research_small_router_stability_v1 import private_smallthinker
        module.register_smallthinker=private_smallthinker().register_smallthinker
    if args.vision==core.VISIONS['qwen25']:
        from src.utils.research_resource_vision_v3 import derived
        binding=derived.resolve_derived_vision(args.vision,preprocessing_profile='qwen_native_bounded_729')
        module=derived.install_private_runner_hooks(module,binding,model_repo=args.model)
    Native=module.ResearchModel
    class Model(Native):
        def __init__(self,current):
            if current.recipe!='4q' or current.qlora_baseline_execution!=definition():raise ValueError('Changed R6 architecture/source binding')
            super().__init__(current)
            for name,parameter in self.named_parameters():
                if 'lora_' in name and parameter.is_floating_point():parameter.data=parameter.data.float()
            from src.utils.research_small_budget_v3 import fixed_clock
            self.tokenizer=fixed_clock(self.tokenizer)
            if current.model==core.MODELS['giga31']:
                from src.eval.research_giga_eot_v1 import install_generation_stop
                install_generation_stop(self)
            audit_trainability(self)
    module.ResearchModel=Model;proxy.__dict__.update(module.__dict__)
    return module,inference,selection


def phase_engine():
    global _ENGINE
    if _ENGINE is None:
        if sha(ROOT/ENGINE)!=ENGINE_SHA:raise ValueError('Shared training engine differs')
        text=(ROOT/ENGINE).read_text()
        for original,replacement in {'common_pool_execution':'qlora_baseline_execution',
                'common_method':'baseline_method','common_phase':'baseline_phase',
                'common_pool_model_only_v1':'qlora_baseline_model_only_v1'}.items():
            if original not in text:raise ValueError('Expected private engine identifier missing')
            text=text.replace(original,replacement)
        module=types.ModuleType('_R6_shared_phase_engine_v1');module.__file__=str(ROOT/ENGINE)
        sys.modules[module.__name__]=module
        exec(compile(text,module.__file__,'exec'),module.__dict__)
        module.BASE=BASE;module.definition=definition;module.backend=backend
        module.configure_args=configure_args;module.audit_trainability=audit_trainability
        _ENGINE=module
    return _ENGINE


def train(job,**kwargs):return phase_engine().train(job,**kwargs)
def validate(job):return phase_engine().validate(job)
