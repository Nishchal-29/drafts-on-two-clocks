"""F.11 opt-in F.10 execution paths; no scheduler/chunk/guard changes."""
import torch
from src.phase_f10 import F10Executor
from src.phase_f9 import F9Engine
from src.execution.f10_policy import GROUPED
from src.execution.folded_gqa_graph import FoldedRouter
from src.execution.fused_projections import FusionRuntime
from src.execution.phase_f_config import Options

class F11Executor(F10Executor):
    def __init__(self,context,opts,fusion,short,bank,variant,graphs,selection,*,trace=False):
        super().__init__(context,opts,fusion,short,bank,GROUPED,trace=trace)
        self.f11_variant=variant;self.f11_shadow=None
        self.graph_decoder=FoldedRouter(self.frozen_decoder,bank.q1,bank.groups,graphs,selection)
    @torch.inference_mode()
    def prefill_chunk(self,request,chunk_size=128):
        if self.f11_shadow is not None:self.f11_shadow.prefill(self,request,chunk_size)
        return super().prefill_chunk(request,chunk_size)
    @torch.inference_mode()
    def decode_batch(self,requests):
        result=super().decode_batch(requests)
        if requests:
            self.q1_events[-1].update(f11_route=self.graph_decoder.last_route,f11_folded=self.graph_decoder.last_choice)
        return result
    def get_stats(self):
        s=super().get_stats()
        return {**s,'f11_variant':self.f11_variant,
                'f11_folded_calls':sum(bool(e.get('f11_folded')) for e in self.q1_events),
                'f11_optimized_q1_calls':sum(bool(e['graph'] or e.get('f11_folded')) for e in self.q1_events)}

def make_phase_f11(context,variant,*,short,bank,costs,graphs,selection,cold_arm=None,trace=False):
    if cold_arm is not None or getattr(context.target,'_phase_f_fusion',None) is not None:raise ValueError('Invalid F.11 path')
    opts=Options(selective_logits=True,batched_prefix=True);fusion=FusionRuntime(context.target,'none')
    ex=F11Executor(context,opts,fusion,short,bank,variant,graphs,selection,trace=trace)
    return F9Engine(context,opts,fusion,executor=ex,budgeted=False,costs=costs)
