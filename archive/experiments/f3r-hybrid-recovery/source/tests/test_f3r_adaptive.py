"""CPU-only contracts for F.3R.4; actual kernels require the pinned T4."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.execution.f3r_adaptive_plan import (
    dispatch, ReferenceBudget, validation_plans, arm_name, select_recovery, screen,
)


class TestAdaptiveDispatch(unittest.TestCase):
    def test_final_tail_and_long_prompt(self):
        for b in range(1,8):
            final=dispatch(b,256)
            self.assertEqual((final.mode,final.chunk),('separate',256))
            long=dispatch(b,640)
            self.assertEqual((long.mode,long.chunk),('hybrid',256-b))
            self.assertEqual(dispatch(b,256,'capped').chunk,256-b)
            self.assertEqual(dispatch(b,128).mode,'hybrid')
        self.assertEqual(dispatch(4,508,'adaptive').mode,'separate')
        self.assertEqual(dispatch(4,508,'lookahead').chunk,252)
        self.assertEqual(dispatch(4,256,'lookahead').mode,'separate')
        self.assertEqual(dispatch(0,640).mode,'prefill')

    def test_no_extra_steps_exhaustive(self):
        for b in range(1,8):
            for remaining in range(1,841):
                for mode in ('adaptive','lookahead'):
                    r=remaining;steps=0
                    while r:
                        d=dispatch(b,r,mode)
                        self.assertTrue(1<=d.chunk<=min(r,256))
                        if d.mode=='hybrid':self.assertLessEqual(b+d.chunk,256)
                        r-=d.chunk;steps+=1
                    self.assertLessEqual(steps,(remaining+255)//256)
        for args in [(-1,128),(8,128),(4,0),(4,128,'unknown'),(4,128,'adaptive',257)]:
            with self.assertRaises(ValueError):dispatch(*args)

    def test_reference_budget_lifetime(self):
        b=ReferenceBudget(1000,10)
        self.assertTrue(b.reserve(1,60,11)); self.assertEqual(b.peak,700)
        self.assertTrue(b.reserve(1,60,11))
        self.assertFalse(b.reserve(2,30,2))
        self.assertTrue(b.reserve(2,20,1));self.assertEqual(b.peak,900)
        with self.assertRaises(ValueError):b.reserve(1,61,11)
        b.release(1);self.assertTrue(b.reserve(3,60,11));b.release(2);b.release(3)
        self.assertFalse(b.reserved)
        self.assertFalse(ReferenceBudget(0,10).reserve(0,1,1))

    def test_validation_coverage(self):
        from tools import fixtures
        from src.execution.hybrid_plan import common_prefix
        public=json.loads((Path(__file__).parents[1]/'public-inputs.json').read_text())
        extra={k:[dict(r,request_id='seed:'+r['request_id']) for r in v]
               for k,v in fixtures(public,151936,729).items()}
        lookup={r['request_id']:r for g in [*public.values(),*extra.values()] for r in g}
        plans,skip=validation_plans(public,extra,840,'full')
        self.assertEqual({(p['batch'],p['remaining']) for p in plans if p['context']=='grid'},
                         {(b,r) for b in range(1,8) for r in (128,249,252,255,256,257,512,640,768)})
        self.assertEqual([x['remaining'] for x in skip],[1024])
        self.assertEqual({p['batch'] for p in plans if p['context']=='consecutive-64'},set(range(1,8)))
        self.assertEqual(len({p['case_id'] for p in plans}),len(plans))
        for p in plans:
            pre=lookup[p['request_id']]
            self.assertEqual(p['old_length']+p['remaining'],len(pre['prompt_ids']))
            self.assertEqual(len(set(p['decode_ids'])),p['batch'])
            self.assertNotIn(p['request_id'],p['decode_ids'])
            if p['donor_id']:
                self.assertGreaterEqual(common_prefix(pre['prompt_ids'],lookup[p['donor_id']]['prompt_ids']),p['old_length'])
                self.assertEqual(p['old_length']%16,0)


def fake_arm(ms=100.,prompt=60.,gap=40.,*,valid=True,hybrid=True):
    return dict(exact=valid,finite=True,invariants=True,unresolved=[],trials_exact=True,
        hybrid_steps=int(hybrid),timing=dict(median_full_ms=ms,samples=[
            dict(full_ms=ms,prompt_ms=prompt,worst_gap_ms=gap) for _ in range(3)]))


class TestEvidence(unittest.TestCase):
    def test_recovery_requires_both_control_and_hybrid(self):
        cases=[]
        for i in range(2):
            arms={}
            for recovery,ms in [('cold',150),('retain',100),('checkpoint',50)]:
                for mode in ('separate','hybrid'):
                    arms[arm_name(mode,.015625,recovery)]=fake_arm(ms,valid=not(i==1 and mode=='separate' and recovery=='checkpoint'))
            cases.append(dict(case_id=('drift-05','drift-12')[i],complete=True,arms=arms))
        result=select_recovery(cases)
        self.assertEqual(result['0.015625']['selected'],'retain')
        self.assertIsNone(result['0.0625']['selected'])
        self.assertIsNone(select_recovery(cases[:1])['0.015625']['selected'])

    def test_gate_uses_actual_guarded_latency_and_full_exactness(self):
        key=arm_name('adaptive',.0625,'retain');control=arm_name('separate',.0625,'retain')
        uncapped=arm_name('uncapped',.0625,'retain')
        item=dict(case_id='a',complete=True,arms={key:fake_arm(70,40,30),
            control:fake_arm(),uncapped:fake_arm(), 'separate-raw':fake_arm()})
        def check(full=True,ids=('a',)):
            return screen([item],ids,{key:control},full_suite=full)
        self.assertTrue(check()['ready_for_scheduler_pilot'])
        self.assertFalse(check()['scheduler_authorized'])
        self.assertFalse(check(False)['ready_for_scheduler_pilot'])
        self.assertFalse(check(ids=('a','b'))['ready_for_scheduler_pilot'])
        item['arms'][key]=fake_arm(70,65,30)
        self.assertFalse(check()['ready_for_scheduler_pilot'])
        item['arms'][key]=fake_arm(70,40,30,valid=False)
        self.assertFalse(check()['ready_for_scheduler_pilot'])
        item['arms'][key]=fake_arm(70,40,30)
        item['arms'][key]['trials_exact']=False
        self.assertFalse(check()['ready_for_scheduler_pilot'])
        item['arms'][key]=fake_arm(70,40,30)
        item['arms']['separate-raw']=fake_arm(65,35,20)
        self.assertFalse(check()['ready_for_scheduler_pilot'])


class Token:
    def __init__(self,value):self.value=value
    def item(self):return self.value
    def argmax(self,**kwargs):return self
    def __getitem__(self,key):return self


class TestRuntimeRecoveryContract(unittest.TestCase):
    def setup_probe(self,recovery):
        from phase_f3r_adaptive import AdaptiveProbe
        from phase_f3r import totals
        p=AdaptiveProbe.__new__(AdaptiveProbe)
        p.recovery=recovery;p.profile=False
        p.torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None))
        p.budget=ReferenceBudget(10000,10)
        p.cache=MagicMock()
        p.cache.num_layers=1
        p.stats=totals();p.stats.update(reference_hits=0,reference_misses=0,retention_denied=0,
                                      repair_components_ms={},checkpoint_components_ms={},
                                      checkpoint_builds=0,checkpoint_denied=0,checkpoint_ms=0.)
        dynamic=MagicMock();dynamic.layers=[MagicMock()]
        dynamic.length=2;dynamic.get_seq_length.side_effect=lambda:dynamic.length
        p.build_reference=MagicMock(return_value=(dynamic,Token(10),1))
        def forward(token,cache,kind):
            cache.length+=1
            return SimpleNamespace(past_key_values=cache,logits=Token(token.item()+1))
        p.selective=SimpleNamespace(_serial_forward=MagicMock(side_effect=forward))
        r=SimpleNamespace(request_id='r',prompt_ids=[1,2],output_tokens=5,output_ids=[10],
            kv_slot_id=0,reference_cache=None,reference_token=None,reference_count=0,
            hybrid_tainted=True,partition_tainted=False,f3ra_checkpoint_attempted=False)
        p.cache.get_seq_length.side_effect=lambda slot:len(r.prompt_ids)+len(r.output_ids)
        return p,r

    def test_cold_and_retained_repair(self):
        p,r=self.setup_probe('retain');events=[]
        self.assertEqual(p.repair(r,99,p.stats,events,.01),11)
        self.assertEqual(r.reference_count,2)
        r.output_ids.extend([11,12])
        self.assertEqual(p.repair(r,99,p.stats,events,.01),13)
        self.assertEqual(p.build_reference.call_count,1)
        self.assertEqual(events[-1]['catchup_calls'],1)
        self.assertTrue(events[-1]['reference_reused'])
        p.clear_reference(r)
        self.assertFalse(p.budget.reserved)
        p,r=self.setup_probe('cold')
        self.assertEqual(p.repair(r,99,p.stats,[],.01),11)
        self.assertIsNone(r.reference_cache)

    def test_prior_committed_disagreement_is_not_repaired(self):
        p,r=self.setup_probe('retain');r.output_ids=[99]
        with self.assertRaisesRegex(RuntimeError,'previously committed token'):
            p.repair(r,11,p.stats,[],.01)
        p.cache.rollback.assert_not_called()

    def test_checkpoint_and_first_token_repair(self):
        p,r=self.setup_probe('checkpoint');r.output_ids=[]
        p.checkpoint(r)
        self.assertEqual(r.reference_count,1)
        p.cache.get_seq_length.side_effect=None
        p.cache.get_seq_length.return_value=2
        self.assertEqual(p.repair(r,99,p.stats,[],.01),10)
        self.assertEqual(p.build_reference.call_count,1)
        p.selective._serial_forward.assert_not_called()
        p.clear_reference(r)
        self.assertFalse(p.budget.reserved)

    def test_guard_repairs_before_emitting_and_ignores_clean_rows(self):
        p,r=self.setup_probe('retain')
        clean=SimpleNamespace(hybrid_tainted=False,partition_tainted=False,output_ids=[])
        p.limit=.015625;p.events=[]
        p.stats['mixed_guard_rows']=0
        calls=[]
        p.repair=lambda req,*args:(calls.append(('repair',req)),11)[1]
        p.record_commit=lambda req,t:calls.append(('commit',req,t))
        p.check_rows([r,clean],[99,20],[.015625,0.],'mixed',[True,False])
        self.assertEqual(calls,[('repair',r),('commit',r,11),('commit',clean,20)])
        self.assertEqual(p.stats['mixed_guard_rows'],1)


if __name__=='__main__':unittest.main()
