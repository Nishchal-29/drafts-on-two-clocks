"""CPU-only qualification regressions, including the silent FP16 tie flip."""
import json
import unittest
from pathlib import Path

from src.execution.f3r_qualify_plan import (AA_IDS, ARMS, STRESS_SEEDS, aligned_dispatch,
    margin_audit, high_id_winner, calibrate, compare_case, stress_plans)
from src.execution.f3r_adaptive_plan import validation_plans
from phase_f3r_qualify import summarize


def arm(ms=100.,hybrid=False,exact=True,n=7):
    return dict(exact=exact,trials_exact=exact,finite=True,invariants=True,unresolved=[],
        hybrid_steps=int(hybrid),outputs={'r':[11]},steps=[],stats={},alignment_ok=True,
        max_consecutive=0,margin_audit=margin_audit([]),
        timing=dict(samples=[dict(full_ms=ms,prompt_ms=ms,worst_gap_ms=ms)]*n))


def aa_cases(diff=1.,ms=100.):
    return [dict(case_id=k,arms={'separate-positive-A':arm(ms),'separate-positive-B':arm(ms+diff)}) for k in AA_IDS]


def event(s=.015625,f=0.,st=323,ft=11,*,off=0,exposed=True,prefix=True):
    return dict(request_id='r',offset=off,exposed=exposed,comparable_prefix=prefix,
        fast_matches_oracle=st==ft,oracle=dict(token=st,margin=s,top2_ids=[323,11]),
        fast=dict(token=ft,margin=f,top2_ids=[11,323]),committed=ft)


class TestAlignment(unittest.TestCase):
    def test_drift12_and_final(self):
        d=aligned_dispatch(7,384,128)
        self.assertEqual((d.mode,d.chunk,d.capped_steps),('hybrid',240,2))
        self.assertEqual(aligned_dispatch(7,144,368).chunk,144)
        self.assertEqual(aligned_dispatch(7,135,377).mode,'hybrid')
        self.assertEqual(aligned_dispatch(7,384,129).reason,'unaligned-prefix')
        self.assertEqual(aligned_dispatch(7,256,0).reason,'extra-iteration')
        self.assertEqual(aligned_dispatch(0,256,0).mode,'prefill')

    def test_no_extra_iterations(self):
        for b in range(1,8):
            for remaining in range(1,840):
                for requested in (64,128,256):
                    old=128;left=remaining;steps=0
                    while left:
                        d=aligned_dispatch(b,left,old,requested)
                        if d.mode=='hybrid':
                            self.assertLessEqual(b+d.chunk,256)
                            if d.chunk<left:
                                self.assertEqual((old%16,d.chunk%16,(old+d.chunk)%16),(0,0,0))
                        old+=d.chunk;left-=d.chunk;steps+=1
                    self.assertLessEqual(steps,(remaining+requested-1)//requested)

    def test_full_plan_and_consecutive_coverage(self):
        from tools import fixtures
        inputs=json.loads(Path('public-inputs.json').read_text())
        extra={}
        for seed in (729,42):
            for family,rows in fixtures(inputs,151936,seed).items():
                extra[f'{family}-seed{seed}']=[dict(r,request_id=f'{seed}:{r["request_id"]}') for r in rows]
        plans,skipped=validation_plans(inputs,extra,840,'full')
        self.assertEqual(len(plans),98);self.assertEqual([s['remaining'] for s in skipped],[1024])
        consecutive=[p for p in plans if p['context']=='consecutive-64']
        self.assertEqual([p['batch'] for p in consecutive],list(range(1,8)))
        for p in consecutive:
            old=p['old_length'];left=p['remaining']
            for _ in range(8):
                d=aligned_dispatch(p['batch'],left,old,64)
                self.assertEqual((d.mode,d.chunk),('hybrid',64));left-=64;old+=64
            self.assertEqual(left,0)


class TestTieAudit(unittest.TestCase):
    def test_zero_collapse_and_reverse(self):
        a=margin_audit([event(),event(0,.015625,11,323,off=1),event(0,0,11,11,off=2),
              event(off=3,prefix=False),event(off=4,exposed=False),event()])
        self.assertEqual(a['positive_to_zero'],2)
        self.assertEqual(a['positive_to_zero_flips'],2)
        self.assertEqual(a['high_id_collapses'],2)
        self.assertEqual(a['high_id_to_lower_zero_flips'],2)
        self.assertEqual(a['zero_to_positive_flips'],1)
        self.assertEqual(a['distinct_zero'],2)
        self.assertEqual(a['distinct_zero_flips'],1)
        self.assertEqual(a['excluded_prefix'],1)
        self.assertTrue(high_id_winner(event()['oracle']))
        self.assertFalse(high_id_winner(event(st=11)['oracle']))

    def test_stress_mines_exact_requests_without_mutation(self):
        rows=[dict(request_id=f'r{i}',prompt_ids=[i]*257,output_tokens=4) for i in range(9)]
        traces={r['request_id']:[event(s=.2)['oracle']]*4 for r in rows}
        traces['r2'][0]=event()['oracle'];traces['r2'][2]=event(s=0)['oracle']
        plans,targets=stress_plans(rows,traces,STRESS_SEEDS[0])
        self.assertEqual(len(plans),1);self.assertEqual(len(targets),2)
        p=plans[0];self.assertEqual((p['request_id'],p['old_length'],p['remaining']),('r2',256,1))
        self.assertNotIn('r2',p['decode_ids'])
        self.assertEqual([t['offset'] for t in targets],[0,2])
        self.assertEqual(rows[2]['prompt_ids'],[2]*257)


class TestCalibration(unittest.TestCase):
    def test_fixed_floor_and_cap(self):
        self.assertTrue(calibrate(aa_cases())['passed'])
        cal=calibrate(aa_cases(8.,1000.))
        self.assertTrue(cal['passed']);self.assertGreater(cal['metrics']['full_ms']['locked_ratio'],0)
        self.assertFalse(calibrate(aa_cases(8.,100.))['passed'])
        self.assertFalse(calibrate(aa_cases()[:-1])['passed'])
        c=dict(case_id='c',arms={'adaptive-positive':arm(104.),'separate-positive':arm(),'separate-raw':arm()})
        self.assertFalse(compare_case(c,calibrate(aa_cases()))['violations'])
        c['arms']['adaptive-positive']['hybrid_steps']=1
        self.assertTrue(compare_case(c,calibrate(aa_cases()))['violations'])

    def test_fallback_requires_equivalent_steps(self):
        c=dict(case_id='c',arms={'adaptive-positive':arm(),'separate-positive':arm(),'separate-raw':arm()})
        self.assertTrue(compare_case(c,calibrate(aa_cases()))['fallback_equivalent'])
        c['arms']['adaptive-positive']['steps']=[dict(mode='separate',chunk=128)]
        self.assertFalse(compare_case(c,calibrate(aa_cases()))['fallback_equivalent'])


class TestQualification(unittest.TestCase):
    def report(self):
        def case(k,hybrid=True,b=1,**extra):
            a={name:arm(70 if hybrid and name.startswith('adaptive') else 100,hybrid and name.startswith('adaptive'),n=3) for name in ARMS}
            if hybrid:
                for name in ('adaptive-positive','adaptive-raw'):
                    a[name]['steps']=[dict(mode='hybrid',batch=b)];a[name]['max_consecutive']=8
            return dict(case_id=k,complete=True,arms=a,batch=b,context='consecutive-64',donor_id='p',**extra)
        cases=[case(f'c{i}',i!=0,b=1+i%7) for i in range(98)]
        hist=[case('drift-05'),case('drift-12')]
        for c in hist:
            for mode in ('hybrid','separate'):
                for g in ('raw','positive'):c['arms'][f'legacy-{mode}-{g}']=arm(n=3)
        stress=[];mining=[]
        for seed in STRESS_SEEDS:
            rid=f'{seed}:r';c=case(f'tie-{seed}',seed=seed,request_id=rid)
            e=event(f=.015625,ft=323);e['request_id']=rid
            c['arms']['adaptive-positive']['margin_audit']=margin_audit([e]);stress.append(c)
            mining.append(dict(seed=seed,plans=[dict(case_id=c['case_id'])],targets=[dict(request_id=rid,offset=0,**e['oracle'])]))
        align=[dict(case_id='a',arms={'adaptive-positive-aligned':arm(n=3),'adaptive-positive-unaligned':arm(n=3)})]
        return dict(cases=cases,case_ids=[c['case_id'] for c in cases],historical=hist,stress_cases=stress,
            mining=mining,calibration=calibrate(aa_cases()),alignment_cases=align,alignment_ids=['a'],
            historical_reproduction=dict(reproduced=True))

    def test_pass_and_fail_closed_zero_collapse(self):
        r=self.report();self.assertTrue(summarize(r)['ready_for_scheduler_pilot'])
        self.assertFalse(summarize(r)['scheduler_authorized'])
        r['stress_cases'][0]['arms']['adaptive-raw']['margin_audit']=margin_audit([event()])
        s=summarize(r);self.assertFalse(s['ready_for_scheduler_pilot'])
        self.assertIn('zero_shortcut_not_disproved',s['failed_checks'])

    def test_missing_target_and_inexact_trial_fail(self):
        r=self.report();r['stress_cases'][0]['arms']['adaptive-positive']['margin_audit']=margin_audit([])
        r['cases'][4]['arms']['adaptive-positive']['trials_exact']=False
        s=summarize(r)
        self.assertIn('stress_coverage',s['failed_checks']);self.assertIn('numerical_exact',s['failed_checks'])


if __name__=='__main__':unittest.main()
