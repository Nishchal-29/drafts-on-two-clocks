"""CPU policy regressions and optional torch CPU layout tests."""
from pathlib import Path
import unittest
from unittest.mock import patch

from src.execution.cold_sdpa import ARMS, ORIGINAL, EXPAND, REPEAT, MASK, cold_eligible, expand_kv, cold_sdpa_scope
from src.execution.f5_policy import (CHUNKS, FROZEN, LOGITS, COLD, COMBINED, target_cases,
    probe_summary, variants_for, calibration, qualification_summary, schedule)

try:
    import torch
except ImportError:
    torch=None


def report_fixture():
    numeric=[]
    for rid,targets in target_cases().items():
        oracle=[99]*(max(o for o,_ in targets)+1)
        for o,t in targets: oracle[o]=t
        q=128 if rid!='314159:x-9' else 1
        numeric.append(dict(request_id=rid,oracle=oracle,first_chunk=q,arms={a:dict(
            complete=True,exact=True,finite_kv=True,ownership_ok=True,token_ids=list(oracle),
            changed_calls=0 if a==ORIGINAL or q==1 else 28) for a in ARMS}))
    timing=[dict(chunk=q,final=f,arms={a:dict(complete=True,wall_ms=[50. if a==ORIGINAL else 40.]*7,
        predictions=[17 if f else None]*7) for a in ARMS}) for q in CHUNKS for f in (False,True)]
    profiles=[dict(chunk=q,final=f,arm=a,complete=True,backend='math' if a==ORIGINAL else 'memory-efficient',
        changed_calls=0 if a==ORIGINAL else 28) for q in (128,512) for f in (False,True) for a in ARMS]
    return dict(settings=dict(repeats=7,layers=28),numerical=numeric,timing=timing,profiles=profiles,
                pinned_canary_exact=True,warmup_complete=True)


def trial(ttft=1000.,gap=90.,make=2000.,exact=True,exposure=0):
    return dict(exact=exact,metrics=dict(p95_ttft_ms=ttft,p95_worst_gap_ms=gap,makespan_ms=make,
        peak_allocated_mib=5000.),cold_changed_prefills=exposure)


class TestPolicy(unittest.TestCase):
    def test_scope_and_frozen_targets(self):
        self.assertEqual(sum(map(len,target_cases().values())),19)
        self.assertEqual(len(target_cases()),18)
        self.assertEqual(schedule(513,128),[128,128,128,128,1])
        self.assertTrue(cold_eligible(0,128)); self.assertFalse(cold_eligible(16,128)); self.assertFalse(cold_eligible(0,1))

    def test_complete_probe_can_select_one_arm(self):
        r=report_fixture(); s=probe_summary(r)
        self.assertEqual(s['selected_cold_arm'],EXPAND); self.assertEqual(len(variants_for(s)),4)
        r['numerical'][0]['arms'][EXPAND]['token_ids'][15]=323
        s=probe_summary(r); self.assertEqual(s['selected_cold_arm'],REPEAT)
        r['numerical'][0]['arms'][REPEAT]['exact']=False
        s=probe_summary(r); self.assertIsNone(s['selected_cold_arm']); self.assertEqual(variants_for(s),(FROZEN,LOGITS))
        self.assertFalse(s['scheduler_authorized'])

    def test_missing_shapes_block_but_failed_arms_allow_logits(self):
        r=report_fixture(); r['timing'].pop(); s=probe_summary(r)
        self.assertFalse(s['complete']); self.assertRaises(ValueError,variants_for,s)
        r=report_fixture()
        for row in r['profiles']:
            if row['arm']!=ORIGINAL: row['backend']='math'
        self.assertEqual(variants_for(probe_summary(r)),(FROZEN,LOGITS))

    def test_speed_gate_both_c128_forms(self):
        r=report_fixture()
        for row in r['timing']:
            if row['chunk']==128 and not row['final']:
                for a in ARMS[1:]: row['arms'][a]['wall_ms']=[45.]*7
        self.assertIsNone(probe_summary(r)['selected_cold_arm'])

    def test_independent_logits_and_noisy_calibration(self):
        pairs={k:[dict(a=trial(),b=trial()) for _ in range(5)] for k in ('burst','pressure','cold-no-prefix')}
        cal=calibration(pairs,5); self.assertTrue(cal['passed'])
        names=[FROZEN,LOGITS,COLD,COMBINED]
        groups={k:{FROZEN:[trial()]*3,LOGITS:[trial(ttft=935.)]*3,
            COLD:[dict(exact=False,metrics=None)]*3,COMBINED:[trial(ttft=930.,exposure=12)]*3} for k in pairs}
        r=dict(workloads=groups,expected_trials={k:3 for k in pairs},variants=names,calibration=cal,oracle_ties_exact=True)
        s=qualification_summary(r); self.assertTrue(s['logits_eligible']); self.assertNotIn(COLD,s['eligible_variants'])
        self.assertIn(COMBINED,s['eligible_variants']); self.assertFalse(s['auto_promoted'])
        pairs['burst']=[dict(a=trial(),b=trial(ttft=1200.)) for _ in range(5)]
        self.assertFalse(calibration(pairs,5)['passed'])

    def test_cold_fixture_and_prior(self):
        import json
        from phase_f5_tools import cold_workload
        from phase_f5_probe import select_prior
        project=Path(__file__).resolve().parents[1]; inputs=json.loads((project/'public-inputs.json').read_text())
        rows=cold_workload(inputs)
        self.assertEqual(len(rows),len(inputs['burst']))
        self.assertEqual(len({tuple(r['prompt_ids'][:16]) for r in rows}),len(rows))
        self.assertEqual([len(r['prompt_ids']) for r in rows],[len(r['prompt_ids']) for r in inputs['burst']])
        if list((project/'results').glob('phase_f43_probe_*.json')):
            self.assertTrue(select_prior(project).exists())


@unittest.skipIf(torch is None,'torch unavailable (run on pinned Colab)')
class TestTorchLayout(unittest.TestCase):
    def test_gqa_order_and_storage(self):
        kv=torch.arange(2*16*128).reshape(1,2,16,128)
        expected=kv.repeat_interleave(6,dim=1)
        self.assertTrue(torch.equal(expand_kv(kv,12,EXPAND),expected))
        self.assertTrue(torch.equal(expand_kv(kv,12,REPEAT),expected))
        self.assertNotEqual(expand_kv(kv,12,EXPAND).untyped_storage().data_ptr(),kv.untyped_storage().data_ptr())

    def test_mask_causal_and_restore(self):
        import torch.nn.functional as F
        q=torch.zeros(1,12,16,128); kv=torch.zeros(1,2,16,128)
        def fake(query,key,value,**kw):
            self.assertEqual(key.shape[1],12); self.assertFalse(kw['enable_gqa']); self.assertFalse(kw['is_causal'])
            self.assertTrue(torch.equal(kw['attn_mask'][0,0],torch.ones(16,16,dtype=torch.bool).tril()))
            return query
        with patch.object(F,'scaled_dot_product_attention',fake):
            with cold_sdpa_scope(MASK,16,expected_layers=1,capture=True) as info:
                F.scaled_dot_product_attention(q,kv,kv,enable_gqa=True,is_causal=True)
            self.assertEqual(info['changed_calls'],1); self.assertIs(F.scaled_dot_product_attention,fake)
            with self.assertRaises(RuntimeError):
                with cold_sdpa_scope(REPEAT,16,expected_layers=1):
                    F.scaled_dot_product_attention(q,kv,kv,enable_gqa=True,is_causal=False)
            self.assertIs(F.scaled_dot_product_attention,fake)


if __name__=='__main__': unittest.main()
