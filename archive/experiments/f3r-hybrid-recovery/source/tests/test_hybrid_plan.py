"""Dependency-free tests for F.3 layout, representative fixtures and no-go gates."""
import json
import unittest
from pathlib import Path
from src.execution.hybrid_plan import (packed_layout, representative_cases, shape_grid, MODES,
                                       first_mismatch, numeric_summary, crossover)


class TestHybridPlan(unittest.TestCase):
    def test_pad_260_to_264_and_select_logits(self):
        segments,n,indices=packed_layout([4,0,2,6],[101,128,700,83],1,128,256,True,840,True)
        self.assertEqual(n,264)
        self.assertEqual(indices,[0,1,2,3,259])
        self.assertEqual(segments[-1].packed_start,4)
        self.assertEqual(segments[-1].packed_end,260)
        self.assertEqual(segments[-1].slot,1)
        self.assertEqual(sum(s.query_length for s in segments),260)
        _,n,indices=packed_layout([4,0,2,6],[101,128,700,83],1,128,256,False,840,False)
        self.assertEqual((n,indices),(260,[0,1,2,3]))

    def test_bad_slots_and_dummy_boundary(self):
        for args in [([0,0],[1,1],1,0,32,True,840,True),([0],[839],1,0,32,True,840,False),
                     ([0],[1],1,830,32,True,840,False),([0],[0],1,0,32,True,840,False)]:
            with self.assertRaises(ValueError): packed_layout(*args)
        self.assertEqual(packed_layout([0],[838],1,583,256,True,840,True)[0][-1].old_length,583)

    def test_public_cases_cover_batch_and_chunk_pairs(self):
        data=json.loads((Path(__file__).resolve().parents[1]/'public-inputs.json').read_text())
        cases=representative_cases(data)
        self.assertEqual(len(cases),20)
        self.assertEqual(len({p['request_id'] for p in cases}),20)
        self.assertEqual(len({(p['batch'],p['chunk']) for p in cases}),16)
        self.assertTrue(any(p['old_length']==0 for p in cases))
        self.assertTrue(any(p['noncontiguous'] for p in cases))
        self.assertEqual({p['final'] for p in cases},{False,True})
        rows={r['request_id']:r for group in data.values() for r in group}
        for p in cases:
            if p['donor_id']:
                old=p['old_length']; self.assertEqual(rows[p['donor_id']]['prompt_ids'][:old],rows[p['request_id']]['prompt_ids'][:old])
                self.assertNotEqual(p['donor_id'],p['request_id'])
        self.assertGreater(sum(p['donor_id'] is not None for p in cases),0)

    def test_first_mismatch_includes_length(self):
        self.assertEqual(first_mismatch([1,2],[1,3]),dict(offset=1,actual=2,expected=3))
        self.assertEqual(first_mismatch([1],[1,2]),dict(offset=1,actual=None,expected=2))
        self.assertIsNone(first_mismatch([1,2],[1,2]))

    def evidence(self):
        good=dict(all_exact=True,prefill_exact=True,decode_exact=True,prefix_unchanged=True,
                  finite_margins=True,prefill_kv_max_abs=.01,decode_kv_max_abs=.01,
                  recheck_rows=0,unresolved_rows=[])
        cases=[dict(case_id='c',batch=4,chunk=256,final=True,complete=True,separate=good.copy(),
              **{m:dict(raw=good.copy(),guarded=good.copy()) for m in MODES})]
        report=dict(settings=dict(drift_case_ids=['c']),complete=True,pinned_canary_exact=True,drift_cases=cases,
                    shape_rows=[dict(batch=b,chunk=q,final=f,mode=m,complete=True,raw_gain_vs_selective_ms=16.,
                       guarded_gain_vs_selective_ms=16.,raw_agrees=True,guarded_agrees=True,full_and_selective_agree=True,finite_margins=True,unresolved_rows=[])
                       for b,q,f in shape_grid() for m in MODES])
        return report

    def test_allow_only_covered_shapes_after_full_evidence(self):
        r=self.evidence(); summary=crossover(r)
        self.assertTrue(summary['proceed_to_scheduler'])
        self.assertEqual(sum(row['eligible'] for row in summary['rows']),4)
        r['shape_rows'].pop()
        self.assertFalse(crossover(r)['proceed_to_scheduler'])

    def test_prefill_drift_never_repaired_by_decode_margin(self):
        r=self.evidence()
        for mode in MODES:
            for policy in ('raw','guarded'):
                r['drift_cases'][0][mode][policy].update(all_exact=False,prefill_exact=False)
        self.assertFalse(crossover(r)['proceed_to_scheduler'])
        self.assertEqual(numeric_summary(r)['modes']['unpadded']['raw_prefill_failures'],1)

    def test_recoverable_decode_drift_requires_guarded_timing(self):
        r=self.evidence()
        for mode in MODES:
            r['drift_cases'][0][mode]['raw'].update(all_exact=False,decode_exact=False)
        self.assertTrue(crossover(r)['proceed_to_scheduler'])
        self.assertTrue(all(x['policy']=='stage_a' for x in crossover(r)['rows'] if x['eligible']))
        for row in r['shape_rows']: row['guarded_gain_vs_selective_ms']=14.9
        self.assertFalse(crossover(r)['proceed_to_scheduler'])

    def test_control_inexact_or_nonfinite_or_unresolved_no_go(self):
        r=self.evidence();r['drift_cases'][0]['separate']['all_exact']=False
        self.assertFalse(crossover(r)['proceed_to_scheduler'])
        r=self.evidence()
        for mode in MODES:
            r['drift_cases'][0][mode]['raw']['decode_kv_max_abs']='nonfinite'
            r['drift_cases'][0][mode]['guarded']['unresolved_rows']=['r']
        self.assertFalse(crossover(r)['proceed_to_scheduler'])

if __name__=='__main__': unittest.main()
