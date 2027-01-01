"""F.8: one-segment F.7 scheduler with selected direct-slot prefill graphs."""
from collections import Counter

from phase_f6_executor import make_phase_f6
from phase_f6_policy import shape_name
from src.execution.fused_projections import FusionRuntime
from src.execution.phase_f_config import Options
from src.execution.f7_policy import SELECTIVE
from src.execution.f8_policy import DIRECT
from src.phase_f7 import EventPrefillExecutor, F7Engine, make_phase_f7


class DirectSlotExecutor(EventPrefillExecutor):
    def __init__(self, context, opts, fusion, bank):
        super().__init__(context,opts,fusion,bank)
        self.f8_dispatch=Counter()
        self.f8_direct_events=[]
        self.f8_dispatch_events=[]

    def prefill_chunk(self,request,chunk_size=128):
        old=request.prefill_offset
        q=min(chunk_size,request.remaining_prefill)
        key=(old,q,q==request.remaining_prefill)
        slot=request.kv_slot_id
        route=self.bank.route(key,slot)
        before=len(self.graph_prefill_events)
        result=super().prefill_chunk(request,chunk_size)
        used=len(self.graph_prefill_events)-before
        actual=route if used==1 else 'eager'
        self.f8_dispatch[actual]+=1
        row=dict(request_id=request.request_id,slot=slot,old=old,chunk=q,final=key[2],
                 planned=route,route=actual)
        self.f8_dispatch_events.append(row)
        if actual=='direct': self.f8_direct_events.append(row)
        return result

    def get_stats(self):
        return {**super().get_stats(),'f8_dispatch':dict(self.f8_dispatch),
                'f8_direct_graph_calls':len(self.f8_direct_events),
                'f8_direct_graph_events':list(self.f8_direct_events),
                'f8_dispatch_events':list(self.f8_dispatch_events),
                'f8_direct_shape_hits':dict(Counter(shape_name((e['old'],e['chunk'],e['final']))
                    for e in self.f8_direct_events))}


def make_phase_f8(context,variant,*,short,bank,costs,cold_arm=None):
    if variant==SELECTIVE:
        return make_phase_f7(context,variant,bank=short,reference_bank=None,costs=costs,cold_arm=cold_arm)
    if variant!=DIRECT:
        return make_phase_f6(context,variant,bank=None,cold_arm=cold_arm)
    if cold_arm is not None or getattr(context.target,'_phase_f_fusion',None) is not None:
        raise ValueError('F.8 requires original SDPA and pristine weights')
    opts=Options(selective_logits=True,batched_prefix=True)
    fusion=FusionRuntime(context.target,'none')
    ex=DirectSlotExecutor(context,opts,fusion,bank)
    return F7Engine(context,opts,fusion,executor=ex,budgeted=False,costs=costs)
