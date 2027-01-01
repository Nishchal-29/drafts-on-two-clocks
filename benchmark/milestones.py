"""17 immutable historical milestone definitions and isolated runtime constructors.
The official submission never imports this module or the benchmark config.
"""
import json
from pathlib import Path
from types import MappingProxyType

F11='phase-f11-combined'
F12='phase-f12-complete'
D43='phase-d43-cooldown'
CONFIG=Path(__file__).with_name('milestone_config.json')

def load_config():
    return json.loads(CONFIG.read_text(encoding='utf-8'))

REGISTRY=MappingProxyType({k:MappingProxyType(v) for k,v in load_config()['registry'].items()})
VARIANTS=tuple(load_config()['variants'])

class ArmRuntime:
    """Own exactly the selected historical arm's graph bank, never a union."""
    def __init__(self,ctx,variant,plan=None):
        if plan is None:plan=load_config()
        if variant not in REGISTRY:raise ValueError(f"Unknown milestone {variant}")
        self.ctx,self.variant=ctx,variant
        self.short=None;self.decode=None;self.runtime=None;self.closed=False
        self.inventory=dict(prefill=0,verify=0,legacy_q1=0,legacy_groups=0,folded=0,graph_count=0)
        self.costs=plan['costs_ms']
        try:
            self.factory=self.prepare(ctx,variant,plan)
        except BaseException:
            self.close();raise

    def prepare(self,ctx,v,p):
        if v=='v0':
            from src.baseline import BaselineEngine
            return BaselineEngine
        if v=='v2':
            from src.static_engine import make_v2
            return make_v2
        if v in ('lean-256-512','bplus-fast','bplus-graph','phase-c','phase-c-graph'):
            from src.phase_b_and_c import make_simple
            return lambda c:make_simple(c,v)
        if v=='phase-d-ngram-local':
            from src.phase_d import make_phase_d
            return lambda c:make_phase_d(c,v,max_draft=4,min_batch_drafts=2,
                logit_margin=.125,guard_scope='verify',guard_fallback='q1-serial')
        if v==D43:
            from src.phase_d import make_phase_d
            # Explicit fixed historical definition, independent of future adapter freeze.
            return lambda c:make_phase_d(c,D43,max_draft=4,min_batch_drafts=2,
                logit_margin=.125,guard_scope='verify',guard_fallback='q1-serial',
                graph_min_batch=None,min_draft_coverage=.35)
        if v=='phase-f1-logits':
            from src.phase_f import make_phase_f
            return lambda c:make_phase_f(c,v)
        if v=='phase-f5s-canonical-logits':
            from src.phase_f5s import make_phase_f5s
            return lambda c:make_phase_f5s(c,v)
        import torch
        from src.cuda_graph_decoder import get_shared_graph_runtime
        cache,_=get_shared_graph_runtime(ctx.target,max_active=8,max_seq_len=840,
            dtype=next(ctx.target.parameters()).dtype,device=ctx.device,contiguous_fast_path=True)
        model=ctx.target
        if v in (F11,F12):
            from src.execution.f12_graph_bank import RuntimeBank
            from src.phase_f12 import make_phase_f12
            self.runtime=RuntimeBank(model,cache,p['f12_plan'],compact=v==F12)
            self.inventory=self.runtime.inventory()
            return lambda c:make_phase_f12(c,v,runtime=self.runtime,costs=self.costs)
        if v=='phase-f6-graph-logits':
            from phase_f6_executor import make_phase_f6
            from src.execution.prefill_graph import PrefillGraphBank
            self.short=PrefillGraphBank(model,cache,list(map(tuple,p['f6_keys'])))
            factory=lambda c:make_phase_f6(c,v,bank=self.short)
        else:
            from src.execution.f7_prefill_graph import SelectivePrefillGraphBank
            self.short=SelectivePrefillGraphBank(model,cache,list(map(tuple,p['short_keys'])))
            if v=='phase-f7-selective-graph':
                from src.phase_f7 import make_phase_f7
                factory=lambda c:make_phase_f7(c,v,bank=self.short,reference_bank=None,costs=self.costs)
            elif v=='phase-f9-combined':
                from src.phase_f9 import make_phase_f9
                from src.execution.exact_verify_graph import SharedDecodeBank
                s=p['f9_selection'];self.decode=SharedDecodeBank(model,cache,self.short,s['q1_keys'],s['verify_keys'])
                factory=lambda c:make_phase_f9(c,v,short=self.short,bank=self.decode,costs=self.costs)
            elif v=='phase-f10-grouped':
                from src.phase_f10 import make_phase_f10
                from src.execution.grouped_decode_graph import ExtendedDecodeBank
                s=p['f10_selection'];self.decode=ExtendedDecodeBank(model,cache,self.short,s['q1_keys'],s['verify_keys'],s['group_keys'])
                factory=lambda c:make_phase_f10(c,v,short=self.short,bank=self.decode,costs=self.costs)
            else:raise ValueError(f'Unknown arm {v}')
        self.inventory.update(prefill=len(self.short.graphs),verify=len(getattr(self.decode,'verify',{})),
            legacy_q1=len(getattr(self.decode,'q1',{})),legacy_groups=len(getattr(self.decode,'groups',{})))
        self.inventory['graph_count']=sum(self.inventory[k] for k in ('prefill','verify','legacy_q1','legacy_groups','folded'))
        return factory

    def close(self):
        if self.closed:return
        self.closed=True
        if self.runtime is not None:self.runtime.close();self.runtime=None
        if self.decode is not None:self.decode.close();self.decode=None
        if self.short is not None:self.short.close();self.short=None
        from src.cuda_graph_decoder import clear_shared_graph_runtimes
        clear_shared_graph_runtimes(self.ctx.target)

    def __enter__(self):return self
    def __exit__(self,*_):self.close()

