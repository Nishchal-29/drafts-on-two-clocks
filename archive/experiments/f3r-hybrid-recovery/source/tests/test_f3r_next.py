import unittest
from types import SimpleNamespace
from src.execution.f3r_next_plan import (ONE_SHOT, PERSISTENT, guard_limit, bounded_chunk,
    boundary_grid, regression_summary, boundary_screen, paired_gain)


class TestF3RNext(unittest.TestCase):
    def test_cap_and_residual(self):
        for b in range(1,8):
            c=bounded_chunk(b,256)
            self.assertEqual(c+b,256)
            self.assertEqual(bounded_chunk(b,256-c),b)
            self.assertEqual(bounded_chunk(b,4,256),4)
        for args in [(0,128),(8,128),(4,0),(4,256,257),(4,256,256,4)]:
            with self.assertRaises(ValueError):bounded_chunk(*args)

    def test_grid_has_baseline_and_boundary_and_skips_invalid(self):
        for b in range(1,8):
            rows=boundary_grid(b);valid={r['packed_rows']:r['chunk'] for r in rows if r['valid']}
            self.assertEqual(valid[256],256-b);self.assertEqual(valid[256+b],256)
            self.assertNotIn(264,valid);self.assertNotIn(288,valid)
            self.assertTrue(all(1<=c<=256 for c in valid.values()))

    def test_guard_limit_and_history(self):
        from phase_f3r_next import TargetedProbe
        p=TargetedProbe.__new__(TargetedProbe)
        req=SimpleNamespace(hybrid_tainted=True,partition_tainted=False)
        clean=SimpleNamespace(hybrid_tainted=False,partition_tainted=False)
        self.assertEqual(guard_limit('downstream-015625'),.015625)
        self.assertEqual(guard_limit('persistent-0625'),.0625)
        self.assertIsNone(guard_limit('raw'))
        self.assertEqual(p.guard_flags([req,clean],'persistent-0625'),[True,False])
        req.hybrid_tainted=False
        self.assertEqual(p.guard_flags([req,clean],'persistent-0625'),[True,False])
        self.assertTrue(p.keep_reference_cache(req))
        self.assertEqual(p.guard_flags([req,clean],'downstream-0625'),[False,False])
        self.assertFalse(p.keep_reference_cache(req))

    def test_regressions_require_both_arms_and_both_cases(self):
        ok=dict(exact=True,finite=True,invariants=True,unresolved=[],stats=dict(repairs=1,checked_rows=10,repair_ms=5.))
        bad={**ok,'exact':False}
        cases=[dict(case_id=i,complete=True,controls={'downstream-015625':ok},policies={'downstream-015625':ok}) for i in ('drift-05','drift-12')]
        result=regression_summary(cases,['downstream-015625'])
        self.assertEqual(result['passing'],['downstream-015625']);self.assertEqual(result['policies']['downstream-015625']['repair_rate'],.1)
        cases[1]['controls']['downstream-015625']=bad
        self.assertEqual(regression_summary(cases,['downstream-015625'])['passing'],[])
        self.assertFalse(regression_summary(cases[:1],['downstream-015625'])['complete'])

    def test_completion_counts_tail_and_decode_progress(self):
        from phase_f3r_next import prompt_completion
        class R:
            def __init__(self,id,n):self.request_id=id;self.prefill_offset=0;self.n=n;self.emitted_count=0;self.output_ids=[];self.is_finished=False
            @property
            def remaining_prefill(self):return self.n-self.prefill_offset
            @property
            def prefill_done(self):return self.remaining_prefill==0
        class FakeProbe:
            def prefill(self,p,c):
                p.prefill_offset+=c
                if p.prefill_done:p.output_ids=[1]
            def mixed(self,d,p,c,hybrid):
                for r in d:r.emitted_count+=1
                self.prefill(p,c)
        p=FakeProbe();d=[R(str(i),0) for i in range(4)]
        result=prompt_completion(p,d,R('pre',256),'hybrid-cap256')
        self.assertEqual([s['chunk'] for s in result['steps']],[252,4])
        self.assertEqual(result['prefill_tokens'],256);self.assertTrue(all(n==2 for n in result['decode_progress'].values()))

    def test_pilot_requires_passing_regression_and_prompt_completion(self):
        micro=[dict(batch=4,packed_rows=260,samples={'hybrid':[{'wall_ms':65.},{'wall_ms':66.}]},medians={'hybrid':65.5}),
               dict(batch=4,packed_rows=256,samples={'hybrid':[{'wall_ms':48.},{'wall_ms':49.}]},medians={'hybrid':48.5},
                    paired_gain_ms=25.,agrees=True,invariants=True)]
        completion=[dict(batch=4,cap_gain_vs_uncapped_ms=8.,cap_gain_vs_separate_ms=10.) for _ in range(2)]
        exact=[dict(batch=4,policies={'raw':{'exact':True},'downstream-0625':{'exact':True}}) for _ in range(2)]
        self.assertFalse(boundary_screen(micro,completion,exact)[3]['pilot_candidate'])
        self.assertTrue(boundary_screen(micro,completion,exact,['downstream-0625'])[3]['pilot_candidate'])
        completion[1]['cap_gain_vs_uncapped_ms']=-1.
        self.assertFalse(boundary_screen(micro,completion,exact,['downstream-0625'])[3]['pilot_candidate'])
        self.assertEqual(paired_gain({'a':[{'wall_ms':5.}],'b':[{'wall_ms':3.}]},'a','b'),2.)


if __name__=='__main__':unittest.main()
