"""F.9 CPU policy tests, including actual historical checkpoint selection."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from phase_f9_qualify import ROOT,parse_args,select_history
from src.execution.f9_policy import *
from src.execution.f5s_policy import case_labels

class F9PolicyTests(unittest.TestCase):
    def test_keys_and_boundaries(self):
        for old,want in [(127,128),(128,256),(255,256),(256,512),(511,512),(512,840),(838,840)]:
            self.assertEqual(q1_key([old]),want)
        self.assertEqual(q1_key([100,300]),512)
        self.assertEqual(verify_key([6],[128],5),(1,5,133,'slot-6'))
        self.assertEqual(verify_key([5,0],[128,257],4),(2,4,261,'gather'))
        for slots,lengths,q in [([0,0],[5,6],5),([8],[4],2),([1],[839],2),([1],[0],5)]:
            with self.assertRaises(ValueError): verify_key(slots,lengths,q)
        with self.assertRaises(ValueError): q1_key([839])
    def test_plan_bounded_and_coverage(self):
        audits={f:dict(stats=dict(f9_q1_events=[dict(key=128),dict(key=840)],
            f9_verify_events=[dict(key=[2,5,100+i,'gather']) for i in range(j,10+j)])) for j,f in enumerate(FAMILIES)}
        plan=capture_plan(audits,4)
        self.assertEqual(plan['q1_keys'],[128])
        self.assertEqual(len(plan['verify_keys']),4)
        self.assertTrue(all(v['verify_captured_calls']>0 for v in plan['coverage'].values()))
    def probe(self,kind,key,gains):
        p=[]
        for i,g in enumerate(gains):
            p.append(dict(order=list(probe_order(i)),reference=dict(wall_ms=40+g,event_ms=40+g),
                          candidate=dict(wall_ms=40,event_ms=40)))
        return dict(kind=kind,key=key,states=[dict(exact_tokens=True,exact_kv=True,exact_margins=True,
                    logical_lengths=True,output_owned=True,pairs=p)])
    def test_selection_rejects_bimodal_outlier_and_numerical_drift(self):
        k=[2,5,133,'gather']
        plan=dict(q1_keys=[256],verify_keys=[k],counts={name('q1',256):20,name('verify',k):3})
        rows={name('q1',256):self.probe('q1',256,[2,2,2,2]),
              name('verify',k):self.probe('verify',k,[0,0,17,19])}
        sel=select_shapes(plan,rows)
        self.assertEqual(sel['q1_keys'],[256]);self.assertEqual(sel['verify_keys'],[])
        rows[name('q1',256)]['states'][0]['exact_kv']=False
        sel=select_shapes(plan,rows);self.assertEqual(sel['mode'],'exploratory-only')
        self.assertEqual(sel['verify_keys'],[k])
        rows[name('verify',k)]['states'][0]['exact_margins']=False
        self.assertEqual(select_shapes(plan,rows)['mode'],'no-exact-shapes')
    def test_variant_and_tie_gate(self):
        selection=dict(q1_keys=[256],verify_keys=[[2,5,133,'gather']],decisions=[
            dict(kind='q1',selected=True,median_gain_ms=2,observed_calls=20),
            dict(kind='verify',selected=True,median_gain_ms=4,observed_calls=3)])
        self.assertEqual(variants_for(selection),list(VARIANTS))
        self.assertEqual(choose_candidate({v:dict(passed=True) for v in VARIANTS},selection),COMBINED)
        self.assertEqual(choose_candidate({DECODE:dict(passed=True),VERIFY:dict(passed=True),COMBINED:dict(passed=False)},selection),DECODE)
        refs={k:{'r':[1]} for k in case_labels()}
        rows={k:dict(exact=True,errors=[],result=dict(token_ids=v),audit=dict(complete=True),f9_checks={'ok':True},
                     stats=dict(f9_q1_events=[],f9_verify_events=[])) for k,v in refs.items()}
        ties=[dict(exact=True,f9_exposed=False,f9_q1_exposed=False,f9_verify_exposed=False) for _ in range(20)]
        self.assertFalse(numerical_gate(rows,refs,ties,DECODE,selection)['passed'])
        rows['burst']['stats']['f9_q1_events']=[dict(key=256,graph=True)]
        gate=numerical_gate(rows,refs,ties,DECODE,selection)
        self.assertTrue(gate['passed']);self.assertFalse(gate['tie_exposure_ok'])
        ties[0].update(f9_exposed=True,f9_q1_exposed=True)
        self.assertTrue(numerical_gate(rows,refs,ties,DECODE,selection)['tie_exposure_ok'])
    def test_actual_history_and_cli(self):
        paths,prior,prev,cases,provenance=select_history()
        self.assertEqual(len(cases),25);self.assertEqual(len(prior['oracle_tie_audit']),20)
        self.assertTrue(provenance['used_as_historical_plan_only'])
        with TemporaryDirectory() as d:
            p=Path(d)/'out.json';a=parse_args(['--out',str(p)])
            self.assertEqual(a.canary,ROOT/'public-oracle.json');self.assertEqual(a.inputs,ROOT/'public-inputs.json')
            p.write_text('{}')
            with redirect_stderr(StringIO()),self.assertRaises(SystemExit): parse_args(['--out',str(p)])
    def fixture(self):
        refs={f:{'r':[1]} for f in FAMILIES}
        def row(f,arm):
            base=arm==FROZEN; candidate=arm in (A,B,COMBINED)
            ms=1000. if base else 950. if not candidate else 800.
            gap=100. if base else 94. if not candidate else 82.
            return dict(exact=True,errors=[],result=dict(token_ids=refs[f]),
                host_timing=dict(complete=True,gc_control_ok=True,wall_ms=ms,process_cpu_ms=ms,main_thread_cpu_ms=ms),
                metrics=dict(p95_ttft_ms=ms,makespan_ms=ms*2,p95_worst_gap_ms=gap,peak_allocated_mib=1000),
                gpu_telemetry=dict(peak_reserved_mib=1050),stats=dict(f9_q1_graph_calls=int(candidate),f9_verify_graph_calls=int(candidate)))
        memory={f:{a:row(f,a) for a in (FROZEN,SELECTIVE,COMBINED)} for f in FAMILIES}
        rounds={f:[dict(order=order_for_round(i),arms={a:row(f,a) for a in ARMS}) for i in range(8)] for f in FAMILIES}
        return refs,memory,rounds
    def test_end_to_end_gate_and_noise(self):
        refs,memory,rounds=self.fixture()
        m=memory_summary(memory,refs,COMBINED);self.assertTrue(m['passed'])
        def report(tie=True,shapes=True):
            return benchmark_summary(rounds,refs,m,COMBINED,dict(mode='qualified'),
                                     tie_exposure_ok=tie,all_selected_shapes_exercised=shapes)
        self.assertTrue(report()['qualified']); self.assertFalse(report(False)['qualified']);self.assertFalse(report(True,False)['qualified'])
        self.assertEqual(len(report()['comparisons']),21)
        for x in rounds['pressure']: x['arms'][A]['metrics']['makespan_ms']+=300
        self.assertFalse(report()['aa_passed']);self.assertTrue(report()['complete'])
        self.assertFalse(report()['qualified'])
        memory['pressure'][COMBINED]['gpu_telemetry']['peak_reserved_mib']+=33
        self.assertFalse(memory_summary(memory,refs,COMBINED)['passed'])
if __name__=='__main__': unittest.main()
