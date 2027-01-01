"""Offline F.5S qualification and real scheduling-helper tests (no CUDA)."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from phase_e_tools import read_json
from phase_f41_tools import digest
from phase_f5_requalify import evidence_digest
from phase_f5s_qualify import (make_cases, heldout_label, validate_numerical, benchmark_stage, fingerprint_sources)
from phase_f5s_probe import TARGETS, check_target
from src.execution.f5r_policy import FAMILIES, calibration
from src.execution.f5s_policy import (CANONICAL, CANONICAL_LOGITS, FROZEN, VARIANTS, HELDOUT_SEEDS,
    case_labels, choose_chunk, canonical_prefill_ready, canonical_trace_checks, mismatch_details,
    numerical_summary, reference_order, benchmark_summary)


def trial(ttft=1000., exact=True, gap=90., make=2000., calls=30, rechecks=2):
    return dict(exact=exact,errors=[] if exact else [{'request_id':'r'}],
        metrics=dict(p95_ttft_ms=ttft,p95_worst_gap_ms=gap,makespan_ms=make,peak_allocated_mib=3700.),
        stats=dict(q1_recheck_calls=rechecks,q1_recheck_rows=rechecks,prefill_calls=calls),
        result=dict(token_ids={'r':[11] if exact else [12]}),audit=dict(complete=True),canonical_checks={'trace':True})


def numerical_fixture():
    return dict(variants=list(VARIANTS),pinned_canary_exact=True,oracle_ties_exact=True,
        workloads={f:{v:trial() for v in VARIANTS} for f in case_labels()},
        oracle_token_ids={f:{'r':[11]} for f in case_labels()})


def timing_fixture():
    pairs={f:[dict(order=['a','b'] if i%2==0 else ['b','a'],a=trial(),b=trial()) for i in range(8)] for f in FAMILIES}
    return dict(settings={'trials':8},calibration=calibration(pairs),orders={f:[reference_order(i) for i in range(8)] for f in FAMILIES},
        workloads={f:{CANONICAL:[trial() for _ in range(8)],CANONICAL_LOGITS:[trial(ttft=940.) for _ in range(8)],
                      FROZEN:[trial(make=1500.,calls=17,exact=False) for _ in range(8)]} for f in FAMILIES})


class Request:
    def __init__(self,n):
        self.prompt_ids=list(range(n)); self.prefill_offset=0; self.kv_slot_id=0
    @property
    def remaining_prefill(self): return len(self.prompt_ids)-self.prefill_offset
    @property
    def prefill_done(self): return self.remaining_prefill==0


class FakeEngine:
    def __init__(self,r,hit=0):
        self.events=[]; self._recheck_this_step=False; self.recheck_prefill_same_step=0
        self.active_chunk=256; self.idle_chunk=512; self.active={'r':r,'dec':SimpleNamespace(prefill_done=True)}
        self.chunk_histogram={}; self.step_trace=SimpleNamespace(current={}); self.cache=object()
        def match(ids): self.events.append(('match',)); return ([0],hit) if hit else ([],0)
        def restore(cache,slot,blocks): self.events.append(('restore',hit))
        def insert(cache,slot,ids,end): self.events.append(('publish',end))
        def prefill(r,cap):
            q=min(cap,r.remaining_prefill); self.events.append(('prefill',q,cap)); r.prefill_offset+=q
            return 11 if r.prefill_done else None
        self.prefix_cache=SimpleNamespace(match=match,restore_to_slot=restore,insert_from_slot=insert)
        self.executor=SimpleNamespace(prefill_chunk=prefill)
    def commit(self,r,t,emit): self.events.append(('emit',t)); emit(t)


class TestChunkPolicy(unittest.TestCase):
    def test_absolute_boundary_and_cached_policy(self):
        self.assertEqual(choose_chunk(0,129,512,True),128)
        self.assertEqual(choose_chunk(65,300,256,True),63)
        self.assertEqual(choose_chunk(128,129,256,True),128)
        self.assertEqual(choose_chunk(256,1,256,True),1)
        self.assertEqual(choose_chunk(16,384,256,False),256)
        with self.assertRaises(ValueError): choose_chunk(0,0,256,True)

    def test_cold_policy_persists_and_publication_before_emit(self):
        r=Request(257); e=FakeEngine(r); seen=[]
        while not r.prefill_done: canonical_prefill_ready(e,r,seen.append)
        self.assertEqual(e.events,[('match',),('prefill',128,128),('publish',128),('prefill',128,128),('publish',256),
                                   ('prefill',1,1),('publish',257),('emit',11)])
        self.assertEqual(seen,[11]); self.assertTrue(r.canonical_cold_prefill)
        self.assertEqual(e.chunk_histogram,{128:2,1:1}); self.assertTrue(e.step_trace.current['prefill_ran'])

    def test_cached_request_keeps_baseline_caps_and_no_second_lookup(self):
        r=Request(400); e=FakeEngine(r,hit=16)
        canonical_prefill_ready(e,r,lambda _:None); e.active.pop('dec')
        canonical_prefill_ready(e,r,lambda _:None)
        self.assertFalse(r.canonical_cold_prefill)
        self.assertEqual(e.events,[('match',),('restore',16),('prefill',256,256),('publish',272),
                                  ('prefill',128,512),('publish',400),('emit',11)])

    def test_actual_trace_check_and_cached_mismatch_provenance(self):
        audit=dict(prefills=[dict(request_id='a',old=0,chunk=128,cap=128,final=False),
            dict(request_id='a',old=128,chunk=1,cap=1,final=True),dict(request_id='b',old=16,chunk=129,cap=256,final=True)],
            prefix_restores=[dict(request_id='b',tokens=16,donors=['a'])])
        rows=[dict(request_id='a',prompt_ids=[0]*129),dict(request_id='b',prompt_ids=[1]*145)]
        stats=dict(prefill_chunk_histogram={128:1,1:1,129:1},prefix_hit_tokens=16,
            phase_f_options={'selective_logits':True},final_prefill_logit_rows=2,final_prefill_logits_avoided=128)
        self.assertTrue(all(canonical_trace_checks(audit,rows,stats).values()))
        d=mismatch_details([dict(request_id='b',position_zero_based=4)],audit)[0]
        self.assertEqual(d['prefix_hit_tokens'],16); self.assertEqual(d['prefix_donors'],['a'])
        audit['prefills'][0]['chunk']=129
        self.assertFalse(canonical_trace_checks(audit,rows,stats)['chunk_continuity'])


class TestQualification(unittest.TestCase):
    def test_matrix_and_holdout_cases(self):
        root=Path(__file__).resolve().parents[1]
        cases=make_cases(151936,read_json(root/'public-inputs.json'),read_json(root/'public-oracle.json'))
        self.assertEqual(tuple(cases),case_labels()); self.assertEqual(len(cases),25)
        self.assertEqual(sum(map(heldout_label,cases)),2*len(HELDOUT_SEEDS))
        self.assertIn('phase_f5s_qualify.py',fingerprint_sources(root)['files'])

    def test_strict_gate_baseline_or_logits_failure(self):
        report=numerical_fixture(); self.assertEqual(numerical_summary(report)['benchmark_variants'],list(VARIANTS))
        group=report['workloads']['pressure-seed104729']; group[CANONICAL_LOGITS]['result']['token_ids']['r']=[12]
        s=numerical_summary(report); self.assertEqual(s['decision'],'blocked-selective-logits')
        self.assertEqual(s['selective_logits_divergent_workloads'],['pressure-seed104729'])
        group[CANONICAL]['result']['token_ids']['r']=[12]
        self.assertEqual(numerical_summary(report)['decision'],'blocked-canonical-inexact')
        report=numerical_fixture(); report['workloads']['burst'][CANONICAL]['canonical_checks']['trace']=False
        self.assertEqual(numerical_summary(report)['decision'],'blocked-canonical-inexact')
        report['workloads'].pop('canary'); self.assertFalse(numerical_summary(report)['complete'])

    def test_probe_donor_not_just_token_match(self):
        target=TARGETS[-1]; ids=[0]*6+[311]; row=trial(); row['result']['token_ids']={'x-194':ids}
        row['audit']=dict(complete=True,prefills=[dict(request_id='x-194',chunk=17)],
            prefix_restores=[dict(request_id='x-194',tokens=16,donors=['x-83'],cold_roots=[])])
        self.assertTrue(check_target(target,ids,row)['passed'])
        row['audit']['prefix_restores'][0]['cold_roots']=['x-83']
        self.assertFalse(check_target(target,ids,row)['passed'])

    def test_reference_balanced_and_never_eligibility_gate(self):
        orders=[reference_order(i) for i in range(8)]
        self.assertEqual(Counter(order.index(FROZEN) for order in orders),{0:4,2:4})
        self.assertEqual(Counter(tuple(v for v in order if v!=FROZEN) for order in orders),{VARIANTS:4,VARIANTS[::-1]:4})
        n=numerical_fixture(); summary=numerical_summary(n); r=timing_fixture()
        result=benchmark_summary(r,summary,n['oracle_token_ids'])
        self.assertEqual(result['recommended_variant'],CANONICAL_LOGITS); self.assertEqual(result['timed_failed_workloads'][FROZEN],list(FAMILIES))
        self.assertTrue(any(x['metric']=='prefill_calls' and x['paired_delta']==13 for x in result['reference_only']))
        r['workloads']['pressure'][CANONICAL_LOGITS][0]['metrics']['p95_worst_gap_ms']=120.
        self.assertEqual(benchmark_summary(r,summary,n['oracle_token_ids'])['recommended_variant'],CANONICAL)
        r=timing_fixture(); r['workloads']['burst'][CANONICAL][0]['result']['token_ids']['r']=[12]
        self.assertIsNone(benchmark_summary(r,summary,n['oracle_token_ids'])['recommended_variant'])
        r=timing_fixture()
        for row in r['workloads']['burst'][CANONICAL_LOGITS]: row['stats']['q1_recheck_rows']=3
        self.assertEqual(benchmark_summary(r,summary,n['oracle_token_ids'])['recommended_variant'],CANONICAL)

    def test_checkpoint_validation_rechecks_hashes_and_raw_tokens(self):
        n=numerical_fixture(); refs=n['oracle_token_ids']; cases={f:[dict(request_id='r',output_tokens=1)] for f in case_labels()}
        fp={'source':'test'}; env={'gpu':'T4'}; audit=[{'exact':True}]; tight={f:[] for f in cases if heldout_label(f)}
        summary=numerical_summary(n); n.update(stage='numerical',phase='finished',complete=True,fingerprints=fp,environment=env,
            case_sha256=digest(cases),oracle_sha256=digest(refs),oracle_tie_audit=audit,summary=summary,
            heldout_tight_margins=tight,heldout_tight_margins_sha256=digest(tight),
            numerical_evidence_sha256=evidence_digest(n['workloads'],refs,summary))
        with patch('phase_f5s_qualify.read_json',return_value=n),patch('phase_f5s_qualify.oracle_audit',return_value=audit):
            self.assertEqual(validate_numerical('n.json',fp,env,cases,{})[1],summary)
            with self.assertRaises(ValueError): validate_numerical('n.json',{'source':'changed'},env,cases,{})
            n['workloads']['burst'][CANONICAL_LOGITS]['result']['token_ids']['r']=[99]
            with self.assertRaises(ValueError): validate_numerical('n.json',fp,env,cases,{})

    def test_benchmark_never_regenerates_oracles_and_noisy_calibration_stops(self):
        n=numerical_fixture(); summary=numerical_summary(n); n.update(numerical_evidence_sha256='e',oracle_sha256='o')
        cases={f:[{'request_id':'r'}] for f in FAMILIES}
        args=SimpleNamespace(numerical='n.json',cooldown_s=1.5,seed=1,aa_pairs=8,trials=8)
        def fake(ctx,f,rows,refs,v,cooldown): return trial(ttft=940. if v==CANONICAL_LOGITS else 1000.)
        def report(): return dict(fingerprints={},environment={},discarded_warmups={},workloads={},settings={'trials':8})
        with patch('phase_f5s_qualify.validate_numerical',return_value=(n,summary)),patch('phase_f5s_qualify.sha256',return_value='hash'), \
             patch('phase_f5s_qualify.oracle',side_effect=AssertionError('oracle in benchmark')), \
             patch('phase_f5s_qualify.oracle_tight_margins',side_effect=AssertionError('oracle in benchmark')), \
             patch('phase_f5s_qualify.run_one',side_effect=fake) as replay,patch('builtins.print'):
            r=report(); benchmark_stage(args,r,None,cases,{},lambda:None)
            self.assertEqual(replay.call_count,3+48+72); self.assertFalse(r['oracle_regenerated'])
            self.assertEqual(r['summary']['recommended_variant'],CANONICAL_LOGITS)
            replay.reset_mock()
            with patch('phase_f5s_qualify.calibration',return_value={'complete':True,'passed':False}):
                r=report(); benchmark_stage(args,r,None,cases,{},lambda:None)
                self.assertEqual(replay.call_count,3+48); self.assertEqual(r['decision'],'repeat-noisy-calibration')


if __name__=='__main__': unittest.main()
