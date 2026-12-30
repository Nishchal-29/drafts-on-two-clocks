"""Opt-in F.7 scheduling, using only the qualified F.6 arithmetic path."""
from collections import Counter
from dataclasses import asdict
from time import perf_counter

import torch

from phase_f6_executor import GraphPrefillExecutor, make_phase_f6
from phase_f6_policy import shape_name
from src.execution.f5r_audit import ReplayAudit, observe
from src.execution.f5r_policy import quantile
from src.execution.f5s_policy import canonical_prefill_ready, choose_chunk
from src.execution.f7_policy import (SELECTIVE, BUDGETED, VARIANTS, Segment, GAP_BUDGET_MS,
    Q1_FLOOR_MS, PREFIX_RESERVE_MS, pair_decision, peek_prefix_tokens)
from src.execution.fused_projections import FusionRuntime
from src.execution.phase_f_config import Options
from src.phase_f5s import CanonicalColdEngine


class EventPrefillExecutor(GraphPrefillExecutor):
    """Stream events separate queued prefill work from Q1 decode attribution."""
    def __init__(self, context, opts, fusion, bank):
        super().__init__(context,opts,fusion,bank)
        self.f7_prefill_events=[]
        self.f7_q1_events=[]
        self.f7_q1_samples=[]

    def _timed(self, events, call, label):
        start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
        start.record()
        result=call()
        end.record()
        events.append((start,end,label))
        return result

    def prefill_chunk(self, request, chunk_size=128):
        old=request.prefill_offset; q=min(chunk_size,request.remaining_prefill)
        key=(old,q,q==request.remaining_prefill)
        return self._timed(self.f7_prefill_events,
            lambda:super(EventPrefillExecutor,self).prefill_chunk(request,chunk_size),shape_name(key))

    def decode_batch(self, requests):
        return self._timed(self.f7_q1_events,
            lambda:super(EventPrefillExecutor,self).decode_batch(requests),len(requests))

    def q1_reserve(self):
        # Never wait for an event for a scheduling decision. Only harvest a
        # completed prefix of the stream-ordered event list.
        while len(self.f7_q1_samples)<len(self.f7_q1_events):
            a,b,_=self.f7_q1_events[len(self.f7_q1_samples)]
            if not b.query(): break
            self.f7_q1_samples.append(a.elapsed_time(b))
        return max(Q1_FLOOR_MS,quantile(self.f7_q1_samples,.9)) if self.f7_q1_samples else Q1_FLOOR_MS

    def get_stats(self):
        stats=super().get_stats()
        # Replay harness synchronizes AFTER the timed window, before stats.
        def collect(events):
            return [dict(label=label,ms=a.elapsed_time(b)) for a,b,label in events if b.query()]
        prefill=collect(self.f7_prefill_events); q1=collect(self.f7_q1_events)
        return {**stats,'f7_prefill_cuda_event_ms':sum(e['ms'] for e in prefill),
                'f7_q1_cuda_event_ms':sum(e['ms'] for e in q1),
                'f7_prefill_event_samples':prefill,'f7_q1_event_samples':q1,
                'f7_event_counts_complete':len(prefill)==len(self.f7_prefill_events)==stats['prefill_calls'] and
                    len(q1)==len(self.f7_q1_events)==stats['graph_decode_calls']}


class F7Engine(CanonicalColdEngine):
    def __init__(self,context,opts,fusion,*,executor,budgeted,costs,gap_budget_ms=GAP_BUDGET_MS):
        super().__init__(context,opts,fusion,_executor=executor)
        self.budgeted=budgeted; self.costs=dict(costs); self.gap_budget_ms=gap_budget_ms
        self.f7_last_emit={}; self.f7_reasons=Counter(); self.f7_decisions=[]
        self.f7_pair_steps=0; self.f7_first_segments=0; self.f7_segments=0

    def step(self,arrivals,emit):
        def observed(rid,token):
            self.f7_last_emit[rid]=perf_counter()*1000
            emit(rid,token)
        super().step(arrivals,observed)
        for rid in tuple(self.f7_last_emit):
            if rid not in self.active: del self.f7_last_emit[rid]

    def _segment(self,r):
        if r is None: return None
        old=r.prefill_offset
        if old==0:
            old=peek_prefix_tokens(self.prefix_cache.children,self.prefix_cache.block_size,r.prompt_ids)
            cold=old==0
        else:
            cold=r.canonical_cold_prefill
        cap=self.active_chunk if any(req.prefill_done for req in self.active.values()) else self.idle_chunk
        remaining=len(r.prompt_ids)-old
        q=choose_chunk(old,remaining,cap,cold)
        return Segment(r.request_id,old,q,q==remaining,cold)

    def _run_segment(self,r,emit):
        # In numerical mode the F.5R observer wraps this method, not the
        # outer scheduler call; second-segment restore/donation is visible.
        canonical_prefill_ready(self,r,emit)
        self.f7_segments+=1

    def _prefill_ready(self,r,emit):
        if not self.budgeted:
            self.f7_first_segments+=1
            return self._run_segment(r,emit)
        first=self._segment(r)
        self.f7_first_segments+=1
        self._run_segment(r,emit)
        first_wall=self.step_trace.current['prefill_ms']
        # Prefix blocks from first are published before the second is planned.
        second_r=next((req for req in self.active.values() if not req.prefill_done),None)
        second=self._segment(second_r)
        active=[req.request_id for req in self.active.values() if req.prefill_done]
        pending=None; second_cost=None
        first_cost=self.costs.get(shape_name(first.key))
        if first_cost is not None and self.executor.bank.supports(first.key):
            # Completion marker after prefix publication. For a final chunk
            # the token.item() already waited for all forward GPU work.
            done=torch.cuda.Event()
            done.record()
            pending=0. if done.query() else PREFIX_RESERVE_MS if first.final else first_cost+PREFIX_RESERVE_MS
        if second is not None and self.executor.bank.supports(second.key):
            second_cost=self.costs.get(shape_name(second.key))
            # For a new request, the isolated shape probe omits prefix restore.
            # Charge a conservative extra allowance for the copied context.
            if second_cost is not None and second_r.prefill_offset==0 and second.old:
                second_cost+=1.+.5*second.old/128
        q1=self.executor.q1_reserve()
        now=perf_counter()*1000
        age=max((now-self.f7_last_emit[rid] for rid in active),default=0.) if all(rid in self.f7_last_emit for rid in active) else None
        speculative=bool(self.step_trace.current.get('was_speculative'))
        reason,predicted=pair_decision(first,second,active_rows=len(active),age_ms=age,pending_first_ms=pending,
            second_ms=second_cost,q1_ms=q1,speculative=speculative,rechecked=self._recheck_this_step,
            budget_ms=self.gap_budget_ms)
        self.f7_reasons[reason]+=1
        record=dict(step=self.steps,first=asdict(first),second=asdict(second) if second else None,
            active_rows=len(active),emit_age_ms=age,pending_first_ms=pending,second_cost_ms=second_cost,
            q1_reserve_ms=q1,predicted_gap_ms=predicted,reason=reason,was_speculative=speculative,
            rechecked=self._recheck_this_step)
        self.f7_decisions.append(record)
        if reason.startswith('accept-'):
            self._run_segment(second_r,emit)
            self.f7_pair_steps+=1
            self.step_trace.current['prefill_ms']+=first_wall
            self.step_trace.current['f7_prefill_segments']=2
        else:
            self.step_trace.current['f7_prefill_segments']=1

    def get_stats(self):
        return {**super().get_stats(),'f7_budgeted':self.budgeted,'f7_gap_budget_ms':self.gap_budget_ms,
                'f7_first_segments':self.f7_first_segments,'f7_segments':self.f7_segments,
                'f7_pair_steps':self.f7_pair_steps,'f7_pair_reasons':dict(self.f7_reasons),
                'f7_pair_decisions':self.f7_decisions,'f7_emit_state_remaining':len(self.f7_last_emit)}


def instrument_f7(engine):
    audit=ReplayAudit(); engine._f5r_audit=audit
    observe(engine,'_run_segment',audit.ready)
    observe(engine.executor,'prefill_chunk',audit.prefill)
    observe(engine.prefix_cache,'restore_to_slot',audit.restore)
    observe(engine.prefix_cache,'insert_from_slot',audit.publish)
    observe(engine.executor,'verify_batch',audit.verify)
    observe(engine.executor,'_raw_q1_recheck',audit.recheck)


def make_phase_f7(context,variant,*,bank,reference_bank,costs,cold_arm=None):
    if variant not in VARIANTS:
        return make_phase_f6(context,variant,bank=reference_bank,cold_arm=cold_arm)
    if cold_arm is not None or getattr(context.target,'_phase_f_fusion',None) is not None:
        raise ValueError('F.7 requires original SDPA and pristine model')
    opts=Options(selective_logits=True,batched_prefix=True)
    fusion=FusionRuntime(context.target,'none')
    ex=EventPrefillExecutor(context,opts,fusion,bank)
    return F7Engine(context,opts,fusion,executor=ex,budgeted=variant==BUDGETED,costs=costs)
