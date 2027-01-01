"""F.12 CPU policy and actual archived-evidence regression tests."""
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from phase_f12_qualify import select_history,parse_args,evaluate
from src.execution.f12_policy import *
from src.execution.f11_policy import CRITICAL

def record(targets,critical=False):
    return dict(states=[dict(workload=f,**dict.fromkeys(EXACT_FIELDS,True),
        pairs=[dict(order=list(probe_order(i)),reference=dict(wall_ms=41,event_ms=40),
                    candidate=dict(wall_ms=40,event_ms=40)) for i in range(8 if critical else 4)])
        for f,n in targets.items() for _ in range(n)])

class F12Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths,cls.prior,_,cls.n10,cls.n11,cls.n9,cls.cases,_,_=select_history()
        cls.plan=make_plan(cls.n11,cls.n9)

    def test_actual_archive(self):
        p=self.plan
        self.assertEqual(len(self.cases),25)
        self.assertEqual(len(self.prior['oracle_tie_audit']),20)
        self.assertEqual(len(p['added_prefills']),5)
        self.assertEqual(len(p['added_verify']),4)
        self.assertEqual(len(p['prefills']),24)
        self.assertEqual(len(p['verify']),30)
        self.assertEqual(p['legacy_capture_count'],5)
        self.assertEqual(p['expected_capture_count'],57)
        self.assertEqual(len(p['folded']),6)
        self.assertEqual(len(p['folded_graphs']),3)
        self.assertEqual(sum(c['new_prefill_calls'] for c in p['counts'].values()),22)
        self.assertEqual(sum(c['new_verify_calls'] for c in p['counts'].values()),5)
        self.assertEqual(sum(c['prefill_calls'] for c in p['counts'].values()),74)
        self.assertEqual(sum(c['verify_calls'] for c in p['counts'].values()),28)
        self.assertEqual(sum(c['q1_calls'] for c in p['counts'].values()),101)
        self.assertEqual(p['base_prefills'][:len(self.n11['short_selection']['keys'])],self.n11['short_selection']['keys'])
        self.assertEqual(p['base_verify'],self.n11['base_selection']['verify_keys'])
        self.assertEqual(p['probe_state_targets']['verify:8:5:783:gather']['pressure'],2)

    def test_unsafe_archive(self):
        n={**self.n11,'selection':deepcopy(self.n11['selection'])}
        d=n['selection']['decisions'][prefill_key(self.plan['added_prefills'][0])]
        d['exact']=False
        with self.assertRaises(ValueError):make_plan(n,self.n9)
        d['exact']=True
        d['median_event_gain_ms']=-1.1
        with self.assertRaises(ValueError):make_plan(n,self.n9)

    def test_current_probe(self):
        records={k:record(t,k==prefill_key(CRITICAL)) for k,t in self.plan['probe_state_targets'].items()}
        self.assertTrue(probe_summary(self.plan,records)['passed'])
        k=prefill_key(CRITICAL);records[k]['states'][0]['exact_kv']=False
        self.assertFalse(probe_summary(self.plan,records)['passed'])
        records[k]['states'][0]['exact_kv']=True
        records[k]['states'][0]['pairs']=records[k]['states'][0]['pairs'][:4]
        with self.assertRaises(ValueError):probe_summary(self.plan,records)
        del records[k]
        with self.assertRaises(ValueError):probe_summary(self.plan,records)

    def test_numerical_gate_on_archive_shaped_fixture(self):
        # Test-only positive control: reuse real F.11 exact rows and simulate
        # graph dispatch counters after closure. Never save as benchmark evidence.
        rows=deepcopy(self.n11['numerical'][BASE])
        admitted=set(map(tuple,self.plan['prefills']))
        verify=set(map(tuple,self.plan['verify']))
        for row in rows.values():
            s=row['stats']
            s['prefill_graph_events']=[{k:e[k] for k in ('request_id','old','chunk','final')}
                for e in row['audit']['prefills'] if prefill_shape(e) in admitted]
            s['prefill_graph_calls']=len(s['prefill_graph_events'])
            for e in s['f9_verify_events']:e['graph']=tuple(e['key']) in verify
            s['f9_verify_graph_calls']=sum(e['graph'] for e in s['f9_verify_events'])
            row['f12_checks']={'synthetic':True}
        stress=deepcopy(self.n11['stress'][BASE])
        for r in stress.values():r['checks']={'synthetic':True}
        _,g=evaluate(rows,self.prior['oracle_token_ids'],self.prior,self.n10,self.n11,self.plan,stress,{'passed':True})
        self.assertTrue(g['passed'],{k:v for k,v in g.items() if k!='inherited'})
        rows['burst']['stats']['prefill_graph_calls']-=1
        _,g=evaluate(rows,self.prior['oracle_token_ids'],self.prior,self.n10,self.n11,self.plan,stress,{'passed':True})
        self.assertFalse(g['passed']);self.assertFalse(g['full_family_coverage'])

    @staticmethod
    def row(f,value):
        metrics=dict(makespan_ms=value,p95_ttft_ms=value,peak_allocated_mib=4000)
        if f=='pressure':metrics['p95_worst_gap_ms']=value/10
        return dict(exact=True,errors=[],result={'token_ids':{'r':[1]}},metrics=metrics,
            host_timing=dict(complete=True,gc_control_ok=True,wall_ms=value,process_cpu_ms=value,main_thread_cpu_ms=value),
            gpu_telemetry=dict(peak_reserved_mib=4200),
            stats=dict(graph_decode_calls=10,f11_optimized_q1_calls=10,prefill_calls=4,prefill_graph_calls=4,
                       verify_calls=2,f9_verify_graph_calls=2))

    def test_benchmark_stability_not_incremental_gain(self):
        refs={f:{'r':[1]} for f in FAMILIES}
        rounds={f:[dict(order=order_for_round(i),arms={v:self.row(f,1000 if v==FROZEN else 800) for v in ARMS})
                   for i in range(8)] for f in FAMILIES}
        gate=dict(passed=True,selected_shapes_exercised=True,numerical_recovery_ok=True,fixed_stress_exact=True,
            expected_capture_count=57,inherited=dict(numerical_recovery_ok=True,stress_qualification_ok=True,
              q1_tie_exposure=True,verify_tie_exposure_ok=True))
        mem=dict(complete=True,passed=True,device_residency={CANDIDATE:dict(graph_count=57)})
        result=benchmark_summary(rounds,refs,mem,CANDIDATE,gate)
        self.assertTrue(result['qualified'])
        self.assertFalse(result['incremental_makespan_win'])
        rounds['burst'][0]['arms'][A]['stats']['prefill_graph_calls']=3
        r=benchmark_summary(rounds,refs,mem,CANDIDATE,gate)
        self.assertFalse(r['complete_graph_coverage']);self.assertFalse(r['qualified'])
        rounds['burst'][0]['arms'][A]['stats']['prefill_graph_calls']=4
        for r in rounds['burst']:r['arms'][A]['metrics']['makespan_ms']+=100
        r=benchmark_summary(rounds,refs,mem,CANDIDATE,gate)
        self.assertFalse(r['aa_passed']);self.assertFalse(r['qualified'])

    def test_memory_isolation_gate(self):
        refs={f:{'r':[1]} for f in FAMILIES}
        rows={f:{v:self.row(f,1000) for v in (FROZEN,BASE,CANDIDATE)} for f in FAMILIES}
        def snap(free):return dict(device_free_mib=free,device_total_mib=15000)
        res={v:dict(before_capture=snap(10000),after_capture=snap(10000-d),after_teardown=snap(10000),graph_count=n)
             for v,d,n in ((FROZEN,0,0),(BASE,200,53),(CANDIDATE,190,57))}
        r=memory_summary(rows,refs,res)
        self.assertTrue(r['complete']);self.assertTrue(r['passed'])
        self.assertEqual(r['device_residency']['candidate_vs_f11_capture_delta_mib'],-10)
        rows['burst'][CANDIDATE]['metrics']['peak_allocated_mib']+=33
        self.assertFalse(memory_summary(rows,refs,res)['passed'])
        del res[BASE]
        self.assertFalse(memory_summary(rows,refs,res)['complete'])

    def test_cli(self):
        for a in ARMS:self.assertEqual({order_for_round(i).index(a) for i in range(4)},set(range(4)))
        with TemporaryDirectory() as d:
            out=Path(d)/'new.json'
            self.assertEqual(parse_args(['--out',str(out)]).stage,'all')
            self.assertEqual(parse_args(['--stage','benchmark','--qualification','proof.json','--out',str(out)]).stage,'benchmark')
            with self.assertRaises(SystemExit):parse_args(['--stage','benchmark','--out',str(out)])
            out.touch()
            with self.assertRaises(SystemExit):parse_args(['--out',str(out)])

if __name__=='__main__':unittest.main()
