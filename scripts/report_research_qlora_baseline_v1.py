#!/usr/bin/env python3
"""Report R6 with the same metric/table implementation as R4/R5."""
import os,sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    from scripts.report_research_common_pool_v1 import main as publish
    publish(plan_path=ROOT/'configs/research/qlora_baseline_plan_v1.json',
        state_path=ROOT/'runs/research/qlora_baseline_v1/queue_state.json',
        output=ROOT/'research_results/qlora_baseline_v1',title='R6: исходная MoE и языковые QLoRA-адаптеры',
        details='SigLIP2 / Qwen encoders; без новых экспертов, блоков и router adapters.')


if __name__=='__main__':main()
