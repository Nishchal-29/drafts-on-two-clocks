"""F.5R tests require neither model weights nor a GPU."""
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.execution.f5_policy import FROZEN,LOGITS,COLD,COMBINED
from src.execution.f5r_policy import (FAMILIES,case_labels,numerical_summary,balanced_orders,
    calibration,quantile,benchmark_summary,compare)
from src.execution.f5r_audit import instrument,finish
from phase_f5_requalify import (evidence_digest,gpu_telemetry,select_probe,fingerprint_sources,
    validate_numerical,benchmark_stage)
from phase_f41_tools import digest


NAMES=[FROZEN,LOGITS,COLD,COMBINED]


def trial(ttft=1000.,gap=90.,make=2000.,exact=True,exposure=0,recheck=2):
    return dict(exact=exact,errors=[] if exact else [{'mismatch':True}],metrics=dict(p95_ttft_ms=ttft,
        p95_worst_gap_ms=gap,makespan_ms=make,peak_allocated_mib=3700.),stats=dict(q1_recheck_calls=recheck,q1_recheck_rows=recheck),
        result=dict(token_ids={'r':[11] if exact else [12]}),audit=dict(complete=True),cold_changed_prefills=exposure)


def numeric_fixture():
    return dict(variants=NAMES.copy(),workloads={f:{v:trial() for v in NAMES} for f in case_labels()},
                oracle_token_ids={f:{'r':[11]} for f in case_labels()},pinned_canary_exact=True,oracle_ties_exact=True)


def aa_fixture():
    return {f:[dict(order=['a','b'] if i%2==0 else ['b','a'],a=trial(),b=trial()) for i in range(8)] for f in FAMILIES}


def timing_fixture():
    groups={f:{FROZEN:[trial() for _ in range(8)],LOGITS:[trial(ttft=940.,gap=85.) for _ in range(8)],
               COLD:[trial(ttft=930.,exposure=12) for _ in range(8)],
               COMBINED:[trial(ttft=910.,gap=84.,exposure=12) for _ in range(8)]} for f in FAMILIES}
    return dict(workloads=groups,settings=dict(trials=8),variants=NAMES.copy(),orders={f:balanced_orders(NAMES) for f in FAMILIES},
                calibration=calibration(aa_fixture()))


class TestF5RPolicy(unittest.TestCase):
    def test_matrix_and_joint_cold_park(self):
        self.assertEqual(len(case_labels()),19)
        r=numeric_fixture(); s=numerical_summary(r)
        self.assertTrue(s['complete']); self.assertEqual(s['benchmark_variants'],NAMES)
        r['workloads']['pressure-seed314159'][COLD]=trial(exact=False)
        s=numerical_summary(r); self.assertEqual(s['benchmark_variants'],[FROZEN,LOGITS]); self.assertFalse(s['cold_family_qualified'])
        self.assertEqual(s['failed_workloads'][COLD],['pressure-seed314159'])
        r['workloads']['burst'][FROZEN]=trial(exact=False)
        self.assertEqual(numerical_summary(r)['decision'],'blocked-baseline-inexact')

    def test_raw_token_check_and_incomplete(self):
        r=numeric_fixture(); r['workloads']['canary'][COMBINED]['result']['token_ids']['r']=[99]
        self.assertEqual(numerical_summary(r)['benchmark_variants'],[FROZEN,LOGITS])
        r['workloads'].pop('canary'); self.assertFalse(numerical_summary(r)['complete'])

    def test_latin_square_and_alternating_ab(self):
        orders=balanced_orders(NAMES)
        self.assertEqual(orders[:4],orders[4:])
        for p in range(4): self.assertEqual(Counter(o[p] for o in orders),Counter({v:2 for v in NAMES}))
        adj=Counter((a,b) for o in orders[:4] for a,b in zip(o,o[1:]))
        self.assertEqual(len(adj),12); self.assertTrue(all(n==1 for n in adj.values()))
        self.assertEqual(balanced_orders([FROZEN,LOGITS])[:2],[[FROZEN,LOGITS],[LOGITS,FROZEN]])

    def test_calibration_robust_but_bounded(self):
        r=aa_fixture(); cal=calibration(r); self.assertTrue(cal['passed'])
        self.assertAlmostEqual(quantile([0]*7+[100],.9),30.)
        r['burst'][0]['b']['metrics']['p95_ttft_ms']=1100.
        cal=calibration(r); self.assertTrue(cal['passed']); m=cal['metrics']['burst:p95_ttft_ms']
        self.assertAlmostEqual(m['p90_absolute_difference_ms'],30.); self.assertEqual(m['max_absolute_difference_ms'],100.)
        self.assertLessEqual(m['band_ms'],m['bias_limit_ms'])
        for pair in r['burst']: pair['b']['metrics']['p95_ttft_ms']=1100.
        self.assertFalse(calibration(r)['passed'])
        r=aa_fixture(); r['pressure'][0]['order']=['b','a']; self.assertFalse(calibration(r)['complete'])

    def test_incremental_promotion_and_gap_tail(self):
        n=numerical_summary(numeric_fixture()); r=timing_fixture()
        s=benchmark_summary(r,n); self.assertTrue(s['complete']); self.assertEqual(s['recommended_variant'],COMBINED)
        self.assertTrue(s['combined_vs_logits']['eligible']); self.assertFalse(s['auto_promoted'])
        # Single pressure tail outlier cannot be hidden by the median.
        r['workloads']['pressure'][COMBINED][0]['metrics']['p95_worst_gap_ms']=120.
        s=benchmark_summary(r,n); self.assertEqual(s['recommended_variant'],LOGITS)
        r=timing_fixture()
        for row in r['workloads']['cold-no-prefix'][COMBINED]: row['stats']['q1_recheck_rows']=3
        self.assertEqual(benchmark_summary(r,n)['recommended_variant'],LOGITS)

    def test_no_incremental_win_prefers_logits(self):
        n=numerical_summary(numeric_fixture()); r=timing_fixture()
        for family in FAMILIES:
            for row in r['workloads'][family][COMBINED]: row['metrics'].update(p95_ttft_ms=940.,p95_worst_gap_ms=85.)
        self.assertEqual(benchmark_summary(r,n)['recommended_variant'],LOGITS)
        r['orders']['burst'].reverse(); self.assertFalse(benchmark_summary(r,n)['complete'])

    def test_timed_cold_failure_parks_both_and_baseline_blocks(self):
        n=numerical_summary(numeric_fixture()); r=timing_fixture()
        r['workloads']['pressure'][COLD][0]=trial(exact=False)
        s=benchmark_summary(r,n); self.assertFalse(s['cold_family_timed_exact']); self.assertEqual(s['recommended_variant'],LOGITS)
        r['workloads']['burst'][FROZEN][0]=trial(exact=False)
        s=benchmark_summary(r,n); self.assertIsNone(s['recommended_variant']); self.assertEqual(s['decision'],'blocked-timed-baseline-inexact')

    def test_hash_stable_across_json_and_source_provenance(self):
        workload={'x':{'hist':{2:1,16:1,128:1}}}; refs={'x':{'r':[11]}}; summary={'complete':True}
        self.assertEqual(evidence_digest(workload,refs,summary),evidence_digest(json.loads(json.dumps(workload)),refs,summary))
        src=fingerprint_sources(); self.assertIn('src/execution/f5r_policy.py',src['files']); self.assertIn('tests/oracle.py',src['files'])
        root=Path(__file__).resolve().parents[1]
        if list((root/'results').glob('phase_f5_probe_*.json')): self.assertTrue(select_probe(root).is_file())

    def test_gpu_snapshot_missing_fields(self):
        with patch('phase_f5_requalify.subprocess.run',return_value=SimpleNamespace(stdout='0,GPU-x,Tesla T4,1230,5001,61,67.2,91,12345\n')):
            r=gpu_telemetry(); self.assertTrue(r['ok']); self.assertEqual(r['gpus'][0]['clocks.current.sm'],1230.)
        with patch('phase_f5_requalify.subprocess.run',side_effect=FileNotFoundError('missing nvidia-smi')):
            self.assertFalse(gpu_telemetry()['ok'])

    def test_numerical_checkpoint_revalidates_raw_evidence(self):
        n=numeric_fixture(); refs=n['oracle_token_ids']; cases={f:[dict(request_id='r',output_tokens=1)] for f in case_labels()}
        fingerprints={'source':'test-hash'}; env={'gpu':'T4'}; audit=[{'exact':True}]
        summary=numerical_summary(n)
        n.update(stage='numerical',phase='finished',complete=True,fingerprints=fingerprints,environment=env,
            selected_cold_arm='cold-expand-causal',case_sha256=digest(cases),oracle_sha256=digest(refs),
            oracle_tie_audit=audit,summary=summary,numerical_evidence_sha256=evidence_digest(n['workloads'],refs,summary))
        with patch('phase_f5_requalify.read_json',return_value=n),patch('phase_f5_requalify.oracle_audit',return_value=audit):
            self.assertEqual(validate_numerical('n.json',fingerprints,env,cases,{},NAMES,'cold-expand-causal')[1],summary)
            with self.assertRaises(ValueError): validate_numerical('n.json',{'source':'changed'},env,cases,{},NAMES,'cold-expand-causal')
            n['workloads']['burst'][COLD]['result']['token_ids']['r']=[99]
            with self.assertRaises(ValueError): validate_numerical('n.json',fingerprints,env,cases,{},NAMES,'cold-expand-causal')

    def test_benchmark_only_reuses_numerical_and_respects_calibration(self):
        n=numeric_fixture(); summary=numerical_summary(n); n.update(numerical_evidence_sha256='e',oracle_sha256='o')
        cases={f:[{'request_id':'r'}] for f in case_labels()}
        args=SimpleNamespace(numerical='n.json',cooldown_s=1.5,seed=1,aa_pairs=8,trials=8)
        report=dict(fingerprints={},environment={},discarded_warmups={},workloads={},settings=dict(trials=8))
        def fake(ctx,label,rows,refs,v,arm,cooldown): return trial(ttft=910. if v==COMBINED else 940. if v==LOGITS else 1000.,exposure=12 if v in (COLD,COMBINED) else 0)
        with patch('phase_f5_requalify.validate_numerical',return_value=(n,summary)),patch('phase_f5_requalify.sha256',return_value='hash'),\
             patch('phase_f5_requalify.oracle',return_value={'r':[11]}),patch('phase_f5_requalify.run_one',side_effect=fake) as replay:
            benchmark_stage(args,report,None,cases,{},NAMES,'cold-expand-causal',lambda:None)
            self.assertEqual(replay.call_count,3+48+96); self.assertEqual(report['summary']['recommended_variant'],COMBINED)
        # A noisy session ends before any candidate begins and does not ask
        # the numerical stage to repeat.
        report=dict(fingerprints={},environment={},discarded_warmups={},workloads={},settings=dict(trials=8))
        with patch('phase_f5_requalify.validate_numerical',return_value=(n,summary)),patch('phase_f5_requalify.sha256',return_value='hash'),\
             patch('phase_f5_requalify.oracle',return_value={'r':[11]}),patch('phase_f5_requalify.run_one',side_effect=fake) as replay,\
             patch('phase_f5_requalify.calibration',return_value={'complete':True,'passed':False}):
            benchmark_stage(args,report,None,cases,{},NAMES,'cold-expand-causal',lambda:None)
            self.assertEqual(replay.call_count,3+48); self.assertEqual(report['decision'],'repeat-noisy-calibration')


# Fake normal engine calls the exact same observation surfaces as D.4.3.
class FakePrefix:
    block_size=16
    def __init__(self): self.num_blocks=0
    def restore_to_slot(self,manager,slot,ids): pass
    def insert_from_slot(self,manager,slot,prompt_ids,cached_end): self.num_blocks=max(self.num_blocks,cached_end//16)


class FakeExecutor:
    def __init__(self): self.cold_changed_prefills=0; self.verify_calls=0; self.verify_physical_q_histogram={}
    def prefill_chunk(self,r,chunk_size=128):
        if r.prefill_offset==0: self.cold_changed_prefills+=1
        r.prefill_offset+=min(chunk_size,r.remaining_prefill)
    def verify_batch(self,requests,proposals,*,on_group=None):
        self._raw_q1_recheck(requests[:1]); self.verify_calls+=1; self.verify_physical_q_histogram[5]=1
        return [[11] for _ in requests]
    def _raw_q1_recheck(self,requests): return [11]*len(requests),[1.]*len(requests)


class Req:
    def __init__(self,rid,n,slot): self.request_id=rid; self.prompt_ids=[11]*n; self.prefill_offset=0; self.kv_slot_id=slot
    @property
    def remaining_prefill(self): return len(self.prompt_ids)-self.prefill_offset


class FakeEngine:
    def __init__(self): self.prefix_cache=FakePrefix(); self.executor=FakeExecutor()
    def _prefill_ready(self,r,emit):
        if self.prefix_cache.num_blocks:
            self.prefix_cache.restore_to_slot(None,r.kv_slot_id,[0]); r.prefill_offset=16
        self.executor.prefill_chunk(r,256); self.prefix_cache.insert_from_slot(None,r.kv_slot_id,r.prompt_ids,r.prefill_offset)


class TestAudit(unittest.TestCase):
    def test_actual_donation_and_q5_recheck_lineage(self):
        e=FakeEngine(); instrument(e)
        a,b=Req('donor',16,0),Req('receiver',32,1)
        e._prefill_ready(a,None); e._prefill_ready(b,None); e.executor.verify_batch([b,a],[[1,2,3,4],[]])
        result=finish(e,dict(prefill_calls=2,prefill_tokens=32,prefix_hit_requests=1,prefix_hit_tokens=16,
            prefix_stored_blocks=2,cold_changed_prefills=1,verify_calls=1,q1_recheck_calls=1,q1_recheck_rows=1))
        self.assertTrue(result['complete']); self.assertEqual(result['cold_direct_requests'],['donor'])
        self.assertEqual(result['prefix_restores'][0]['donors'],['donor']); self.assertEqual(result['cold_prefix_recipients'],['receiver'])
        self.assertEqual(result['prefix_publications'][1]['cold_roots'],['donor'])
        self.assertEqual(result['exposed_q5_verify_rows'],2); self.assertEqual(result['exposed_q1_recheck_rows'],1)
        self.assertEqual(result['cold_prefill_histogram'],{'16:final':1})


if __name__=='__main__': unittest.main()
