"""F.9 runtime: F.7's scheduler, only ordinary Q1 and _verify_forward dispatch changed."""
from time import perf_counter
import torch
from src.phase_f7 import EventPrefillExecutor,F7Engine
from src.execution.fused_projections import FusionRuntime
from src.execution.phase_f_config import Options
from src.execution.f9_policy import AUDIT,DECODE,VERIFY,COMBINED,q1_key,verify_key
from src.execution.bucketed_decode_graph import BucketRouter

class F9Executor(EventPrefillExecutor):
    def __init__(self,context,opts,fusion,short,bank,variant):
        super().__init__(context,opts,fusion,short)
        self.variant=variant; self.decode_bank=bank; self.shadow=None
        self.frozen_decoder=self.graph_decoder
        self.q1_events=[]; self.verify_events=[]; self.verify_requests=None
        self.verify_graph_wall_ms=0.
        if variant in (DECODE,COMBINED):
            self.graph_decoder=BucketRouter(self.frozen_decoder,bank.q1)
    @torch.inference_mode()
    def decode_batch(self,requests):
        if not requests: return super().decode_batch(requests)
        slots=[r.kv_slot_id for r in requests]; lengths=[self.cache.get_seq_length(s) for s in slots]
        k=q1_key(lengths)
        graph=bool(self.variant in (DECODE,COMBINED) and k in self.decode_bank.q1
                   and not any(self._guard_enabled('graph-q1',r) for r in requests))
        if self.shadow is not None and k in self.shadow.bank.q1:
            self.shadow.q1(k,self,requests)
        event=dict(key=k,graph=graph,slots=slots,old_lengths=lengths,
                   request_ids=[r.request_id for r in requests],offsets=[r.emitted_count for r in requests])
        result=super().decode_batch(requests)
        self.q1_events.append(event)
        return result
    @torch.inference_mode()
    def _raw_q1_recheck(self,requests):
        # Numerical authority deliberately remains untouched.
        return self.frozen_decoder.decode_batch(requests,return_margins=True)
    @torch.inference_mode()
    def verify_batch(self,requests,proposals,*,on_group=None):
        self.verify_requests=dict(request_ids=[r.request_id for r in requests],
                                  offsets=[r.emitted_count for r in requests])
        before=len(self.verify_events)
        try:
            result=super().verify_batch(requests,proposals,on_group=on_group)
            if len(self.verify_events)>before:
                if len(self.verify_events)!=before+1: raise RuntimeError('Unexpected verify event count')
                self.verify_events[-1]['committed_lengths']=[len(g) for g in result]
            return result
        finally: self.verify_requests=None
    @torch.inference_mode()
    def _verify_forward(self,rows,slots,*,guarded):
        lengths=[self.cache.get_seq_length(s) for s in slots]
        key=verify_key(slots,lengths,len(rows[0]))
        if guarded and self.shadow is not None and key in self.shadow.bank.verify:
            self.shadow.verification(key,self,rows,slots)
        graph=bool(guarded and self.variant in (VERIFY,COMBINED) and key in self.decode_bank.verify)
        event=dict(key=list(key),graph=graph,slots=list(slots),old_lengths=lengths,**self.verify_requests)
        if graph:
            started=perf_counter()
            result=self.decode_bank.verify[key].replay(rows,slots,guarded=guarded)
            wall=(perf_counter()-started)*1000
            self.verify_graph_wall_ms+=wall
            # Compatibility: legacy eager_verify_* denotes the eager-shaped
            # forward family, NOT the actual eager execution count in F.9.
            # The explicit F.9 fields below split actual eager and exact graph.
            self.eager_verify_calls+=1
            b=len(rows)
            self.eager_verify_batch_histogram[b]=self.eager_verify_batch_histogram.get(b,0)+1
            self.eager_verify_wall_ms+=wall
        else:
            result=super()._verify_forward(rows,slots,guarded=guarded)
        self.verify_events.append(event)
        return result
    def get_stats(self):
        s=super().get_stats()
        q=sum(e['graph'] for e in self.q1_events); v=sum(e['graph'] for e in self.verify_events)
        return {**s,'f9_variant':self.variant,'f9_q1_events':self.q1_events,'f9_verify_events':self.verify_events,
                'f9_q1_graph_calls':q,'f9_verify_graph_calls':v,'f9_actual_eager_verify_calls':s['eager_verify_calls']-v,
                'f9_verify_graph_wall_ms':self.verify_graph_wall_ms,
                'f9_actual_eager_verify_wall_ms':max(0.,s['eager_verify_wall_ms']-self.verify_graph_wall_ms),
                'f9_legacy_eager_stats_mean_eager_shaped':True}

class F9Engine(F7Engine):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs); self.f9_arrival_steps=[]
    def step(self,arrivals,emit):
        self.f9_arrival_steps.append([r['request_id'] for r in arrivals])
        return super().step(arrivals,emit)
    def get_stats(self):
        return {**super().get_stats(),'f9_arrival_steps':self.f9_arrival_steps}


def make_phase_f9(context,variant,*,short,bank,costs,cold_arm=None):
    if variant not in (AUDIT,DECODE,VERIFY,COMBINED) or cold_arm is not None or getattr(context.target,'_phase_f_fusion',None) is not None:
        raise ValueError('Invalid F9 execution path')
    opts=Options(selective_logits=True,batched_prefix=True)
    fusion=FusionRuntime(context.target,'none')
    executor=F9Executor(context,opts,fusion,short,bank,variant)
    return F9Engine(context,opts,fusion,executor=executor,budgeted=False,costs=costs)
