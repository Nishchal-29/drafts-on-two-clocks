"""CPU-only policy/qualification regression tests, plus real trace contracts."""
import copy
import json
from pathlib import Path
import unittest

from phase_f43_probe import select_evidence
from src.execution.f41_policy import TIE_TARGETS
from src.execution.f43_policy import (chunks,curve_shapes,historical_slot_audit,numeric_plans,
                                      predicted_gap_ms,summarize)
from tools import fixtures


def latency(ms):
    return dict(wall_ms=[ms]*5,cuda_ms=[ms]*5,peak_mib=[10.]*5,predictions=[11]*5)


def report(merged=49.,split=85.):
    plans=[(f'burst-{r}-merge',r,[]) for r in ('b1','b2')]+[(f'cold-{r}-512',r,[]) for r in ('b1','b2')]
    plans.append(('s0','s0',[(15,11)]))
    for seed,ts in TIE_TARGETS.items():
        for rid in dict.fromkeys(r for r,_,_ in ts):
            key=f'{seed}:{rid}'; plans.append((f'tie-{key}',key,[(o,t) for r,o,t in ts if r==rid]))
    numeric=[dict(case_id=case,request_id=rid,oracle=[11],all_exact=True,prefix_unchanged=True,finite_kv=True,
                  ownership_ok=True,targets=[dict(offset=o,expected=t,exact=True) for o,t in targets])
             for case,rid,targets in plans]
    for n in numeric:
        if n['case_id'].startswith('burst-'):
            n.update(changed_schedule=True,actual_expansion=True,plan=dict(old=16),
                     arms=dict(control=dict(chunks=[256,240]),expanded=dict(chunks=[496])))
    trace=dict(supported=True,direct_release_for_p95='b5',opportunities=[
        dict(request_id=rid,estimated_age_before_prefill_ms=.1,releases_slot_for=dest) for rid,dest in [('b1','b8'),('b2','b9')]])
    base=dict(burst=[dict(exact=True,metrics=dict(p95_ttft_ms=1132.))]*3,
              pressure=[dict(exact=True,metrics=dict(p95_worst_gap_ms=93.12))]*3)
    return dict(settings=dict(repeats=5,baseline_trials=3,numerical_case_ids=[a for a,_,_ in plans]),
        pinned_canary_exact=True,discarded_warmup_complete=True,
        historical_slot_audit=dict(trials=[trace,trace]),baseline=base,
        curve=[dict(context=o,chunk=q,final=f,**latency(45.)) for o,q,f in curve_shapes()],
        numerical=numeric,merges=[dict(request_id=r,context=16,chunks=dict(split=[256,240],merged=[496]),
                                      arms=dict(split=latency(split),merged=latency(merged))) for r in ('b1','b2')],
        sdpa_diagnostic=[dict(context=o,final=f,complete=True,backend='math' if o==0 else 'memory-efficient',timing=latency(45.))
                         for o in (0,16) for f in (False,True)],reserves=dict(q1_ms=31.6,prefix_ms=2.86))


class PolicyTests(unittest.TestCase):
    def test_curve_capacity_and_exact_tail(self):
        shapes=curve_shapes()
        self.assertIn((16,496,True),shapes)
        self.assertIn((272,240,True),shapes)
        self.assertTrue(all(o+q+int(not f)<=768 for o,q,f in shapes))
        self.assertEqual(chunks(496,256),[256,240])
        self.assertEqual(chunks(257,256),[256,1])
        self.assertEqual(chunks(129,512),[129])
        with self.assertRaises(ValueError): chunks(496,249)

    def test_deadline(self):
        self.assertAlmostEqual(predicted_gap_ms(53.66,31.60,2.86),93.12)
        self.assertIsNone(predicted_gap_ms(50,31,2,None))
        self.assertIsNone(predicted_gap_ms(float('nan'),31,2))

    def test_strict_proposal_not_authorization(self):
        s=summarize(report())
        self.assertTrue(s['complete']); self.assertTrue(s['all_exact'])
        self.assertEqual(s['mined_offsets_covered'],18)
        self.assertEqual(s['decision'],'f43-expand-pilot-strict')
        self.assertTrue(s['ready_for_scheduler_pilot']); self.assertFalse(s['scheduler_authorized'])

    def test_relaxation_requires_review_even_with_explicit_scenario(self):
        r=report(merged=72.,split=85.)
        r['settings']['low_load_gap_ms']=115.
        s=summarize(r)
        self.assertEqual(s['decision'],'review-low-load-budget')
        self.assertTrue(s['relaxed_scenario_viable']); self.assertFalse(s['ready_for_scheduler_pilot'])
        self.assertFalse(s['scheduler_authorized']); self.assertAlmostEqual(s['raw_compute_gain_ms'],26.)

    def test_no_go_and_incomplete(self):
        r=report(); r['numerical'][-1]['all_exact']=False
        self.assertEqual(summarize(r)['decision'],'f5-numerical-no-go')
        r=report(); r['numerical'][-1]['targets'][0]['exact']=False
        self.assertEqual(summarize(r)['decision'],'f5-numerical-no-go')
        r=report(merged=88.,split=85.)
        self.assertEqual(summarize(r)['decision'],'f5-insufficient-upside')
        for key in ('curve','merges','sdpa_diagnostic','numerical'):
            with self.subTest(key=key):
                r=report(); r[key].pop(); self.assertEqual(summarize(r)['decision'],'blocked-incomplete')
        r=report(); r['merges'][0]['arms']['merged']['predictions']=[12]*5
        r['merges'][1]['arms']['merged']['predictions']=[12]*5
        self.assertEqual(summarize(r)['decision'],'f5-numerical-no-go')
        r=report(); r['numerical'][0]['actual_expansion']=False
        self.assertEqual(summarize(r)['decision'],'f5-numerical-no-go')


class EvidenceTests(unittest.TestCase):
    def test_real_trace_and_mined_schedule(self):
        project=Path(__file__).resolve().parents[1]
        try: audit_path,prior=select_evidence(project)
        except ValueError: self.skipTest('Historical result files not present')
        audit=json.loads(audit_path.read_text()); inputs=json.loads((project/'public-inputs.json').read_text())
        trace=historical_slot_audit(audit,inputs)
        self.assertEqual(trace['pressure_low_load_long_chunks'],0)
        for trial in trace['trials']:
            self.assertTrue(trial['supported']); self.assertEqual(trial['p95_ttft_request'],'b11')
            self.assertEqual(trial['direct_release_for_p95'],'b5')
            self.assertEqual([(o['request_id'],o['releases_slot_for']) for o in trial['opportunities']],[('b1','b8'),('b2','b9')])
        by_id={r['request_id']:r for rows in inputs.values() for r in rows}
        for seed in TIE_TARGETS:
            for rows in fixtures(inputs,151936,seed).values():
                for r in rows: by_id[f"{seed}:{r['request_id']}"]=r
        plans=numeric_plans(by_id); self.assertEqual(len(plans),22)
        self.assertEqual(sum(len(p['targets']) for p in plans),19)
        for p in plans:
            self.assertEqual(sum(p['expanded'])+p['old'],len(by_id[p['request_id']]['prompt_ids']))
            self.assertTrue(all(q%16==0 for q in p['expanded'][:-1]))
        self.assertEqual(next(p for p in plans if p['case_id']=='tie-314159:x-83')['expanded'],[129])
        self.assertEqual(next(p for p in plans if p['case_id']=='tie-314159:y-37')['baseline_active'],[256,1])


if __name__=='__main__': unittest.main()
