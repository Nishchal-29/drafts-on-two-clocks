"""F.10 runtime: only ordinary decode routing and exact Q>1 coverage change."""
import torch
from src.phase_f9 import F9Executor,F9Engine
from src.phase_f7 import EventPrefillExecutor
from src.execution.f9_policy import COMBINED,AUDIT as F9_AUDIT
from src.execution.f10_policy import AUDIT,COVERAGE,GROUPED,route
from src.execution.grouped_decode_graph import ExtendedRouter
from src.execution.fused_projections import FusionRuntime
from src.execution.phase_f_config import Options

class F10Executor(F9Executor):
    def __init__(self,context,opts,fusion,short,bank,variant,*,trace=False):
        # Reuse F.9 exact verification, owned outputs, guarded Stage A, etc.
        super().__init__(context,opts,fusion,short,bank,F9_AUDIT if variant==AUDIT else COMBINED)
        self.f10_variant=variant;self.f10_trace=trace
        self.groups=bank.groups if variant==GROUPED else {}
        if variant!=AUDIT:
            self.graph_decoder=ExtendedRouter(self.frozen_decoder,bank.q1,self.groups)
        self.f10_shadow=None
    @torch.inference_mode()
    def decode_batch(self,requests):
        if not requests:return EventPrefillExecutor.decode_batch(self,requests)
        slots=[r.kv_slot_id for r in requests];lengths=[self.cache.get_seq_length(s) for s in slots]
        guarded=any(self._guard_enabled('graph-q1',r) for r in requests)
        chosen=route(lengths,self.decode_bank.q1,self.groups) if self.f10_variant!=AUDIT and not guarded else ('full',840)
        if self.f10_shadow is not None:self.f10_shadow.q1(self,requests)
        event=dict(key=chosen[1],route=list(chosen),graph=chosen[0]!='full',slots=slots,old_lengths=lengths,
                   request_ids=[r.request_id for r in requests],offsets=[r.emitted_count for r in requests])
        result=EventPrefillExecutor.decode_batch(self,requests)
        self.q1_events.append(event)
        return result
    @torch.inference_mode()
    def _verify_forward(self,rows,slots,*,guarded):
        if guarded and self.f10_shadow is not None:self.f10_shadow.verify(self,rows,slots)
        return super()._verify_forward(rows,slots,guarded=guarded)
    def get_stats(self):
        s=super().get_stats()
        s.update(f10_variant=self.f10_variant,f10_group_calls=sum(e['route'][0]=='group' for e in self.q1_events))
        if self.f10_trace:s['f10_decision_trace']=self.decision_trace
        return s

def make_phase_f10(context,variant,*,short,bank,costs,cold_arm=None,trace=False):
    if variant not in (AUDIT,COVERAGE,GROUPED) or cold_arm is not None or getattr(context.target,'_phase_f_fusion',None) is not None:
        raise ValueError('Invalid F.10 execution path')
    opts=Options(selective_logits=True,batched_prefix=True);fusion=FusionRuntime(context.target,'none')
    ex=F10Executor(context,opts,fusion,short,bank,variant,trace=trace)
    return F9Engine(context,opts,fusion,executor=ex,budgeted=False,costs=costs)
