"""Scheduler boundary tests (no model load); CUDA graph smoke covered in notebook."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    from src.phase_f7 import F7Engine
    from src.execution.f7_policy import Segment
    from phase_f6_policy import shape_name
    import torch
except ImportError:
    F7Engine=None


class Request:
    def __init__(self,rid,n,offset=0,cold=True):
        self.request_id=rid; self.prompt_ids=list(range(n)); self.prefill_offset=offset
        self.canonical_cold_prefill=cold
    @property
    def prefill_done(self): return self.prefill_offset==len(self.prompt_ids)
    @property
    def remaining_prefill(self): return len(self.prompt_ids)-self.prefill_offset


@unittest.skipIf(F7Engine is None,'Requires torch/transformers')
class F7SchedulerTests(unittest.TestCase):
    def engine(self,*requests):
        e=object.__new__(F7Engine)
        e.budgeted=True; e.costs={}; e.gap_budget_ms=95.
        e.f7_last_emit={}; e.f7_reasons=Counter(); e.f7_decisions=[]
        e.f7_pair_steps=e.f7_first_segments=e.f7_segments=0
        e.active={r.request_id:r for r in requests}; e.active_chunk=256; e.idle_chunk=512
        e.step_trace=SimpleNamespace(current={}); e.steps=1; e._recheck_this_step=False
        e.prefix_cache=SimpleNamespace(children={},block_size=16)
        e.executor=SimpleNamespace(bank=SimpleNamespace(supports=lambda k:shape_name(k) in e.costs),
                                   q1_reserve=lambda:35.)
        return e

    def test_same_cold_request_two_segments_at_idle(self):
        r=Request('a',384); e=self.engine(r)
        e.costs={'0:128:intermediate':26.,'128:128:intermediate':26.}
        executed=[]
        def execute(req,emit):
            seg=e._segment(req); executed.append(seg.key); req.prefill_offset+=seg.chunk
            e.f7_segments+=1; e.step_trace.current['prefill_ms']=1.
        e._run_segment=execute
        with patch('src.phase_f7.torch.cuda.Event',return_value=SimpleNamespace(record=lambda:None,query=lambda:False)):
            e._prefill_ready(r,lambda *a:None)
        self.assertEqual(executed,[(0,128,False),(128,128,False)])
        self.assertEqual(r.prefill_offset,256)
        self.assertEqual(e.f7_pair_steps,1); self.assertEqual(e.step_trace.current['prefill_ms'],2.)
        self.assertEqual(e.f7_decisions[0]['reason'],'accept-idle')

    def test_pending_work_blocks_active_and_no_mutating_peek(self):
        a=Request('a',384); dec=Request('d',128,128); e=self.engine(a,dec)
        e.costs={'0:128:intermediate':31.,'128:128:intermediate':31.}
        e.f7_last_emit['d']=0.
        executed=[]
        def execute(req,emit):
            seg=e._segment(req); executed.append(seg.key); req.prefill_offset+=seg.chunk
            e.f7_segments+=1; e.step_trace.current['prefill_ms']=1.
        e._run_segment=execute
        with patch('src.phase_f7.perf_counter',return_value=.001), patch('src.phase_f7.torch.cuda.Event',
                return_value=SimpleNamespace(record=lambda:None,query=lambda:False)):
            e._prefill_ready(a,lambda *args:None)
        self.assertEqual(executed,[(0,128,False)])
        self.assertEqual(e.f7_decisions[0]['reason'],'deadline')
        self.assertEqual(e.prefix_cache.children,{})

    def test_second_plans_after_prefix_publication(self):
        a=Request('a',16); b=Request('b',128); e=self.engine(a,b)
        e.costs={'0:16:final':28.,'16:112:final':25.}
        executed=[]
        def execute(req,emit):
            seg=e._segment(req); executed.append(seg.key); req.prefill_offset=seg.old+seg.chunk
            if req is a:
                e.prefix_cache.children[(-1,tuple(a.prompt_ids))]=0
                e.f7_last_emit['a']=0.
            e.f7_segments+=1; e.step_trace.current['prefill_ms']=1.
        e._run_segment=execute
        with patch('src.phase_f7.perf_counter',return_value=.001), patch('src.phase_f7.torch.cuda.Event',
                return_value=SimpleNamespace(record=lambda:None,query=lambda:False)):
            e._prefill_ready(a,lambda *args:None)
        self.assertEqual(executed,[(0,16,True),(16,112,True)])
        self.assertEqual(e.f7_decisions[0]['reason'],'accept-active')
        self.assertEqual(e.f7_decisions[0]['second']['old'],16)

    def test_no_double_prefill_after_speculation(self):
        a=Request('a',384); e=self.engine(a)
        e.costs={'0:128:intermediate':26.,'128:128:intermediate':26.}
        e.step_trace.current['was_speculative']=True
        calls=[]
        def execute(req,emit):
            calls.append(req.prefill_offset); req.prefill_offset+=128
            e.f7_segments+=1; e.step_trace.current['prefill_ms']=1.
        e._run_segment=execute
        with patch('src.phase_f7.torch.cuda.Event',return_value=SimpleNamespace(record=lambda:None,query=lambda:False)):
            e._prefill_ready(a,lambda *args:None)
        self.assertEqual(calls,[0]); self.assertEqual(e.f7_decisions[0]['reason'],'verify-or-recheck')


if __name__=='__main__': unittest.main()
