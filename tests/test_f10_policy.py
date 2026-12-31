"""F.10 CPU routing, evidence, stress selection and benchmark gates."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from phase_f10_qualify import select_history,parse_args,stress_labels
from src.execution.f10_policy import *

def record(kind,key,gains,*,exact=True):
    pairs=[dict(order=list(probe_order(i)),reference=dict(wall_ms=40+x,event_ms=40+x),
                candidate=dict(wall_ms=40,event_ms=40)) for i,x in enumerate(gains)]
    return dict(kind=kind,key=key,states=[dict(exact_tokens=exact,exact_kv=exact,exact_margins=True,
                logical_lengths=True,output_owned=True,pairs=pairs)])

class F10PolicyTests(unittest.TestCase):
    def test_routes_and_group_boundaries(self):
        self.assertEqual(extent_key([535],[256,544,800]),544)
        self.assertEqual(extent_key([544],[256,544,800]),840)
        self.assertEqual(extent_key([100],[256]),840)
        self.assertEqual(extent_key([544],[256,576,800]),576)
        self.assertEqual(extent_key([799],[800]),800)
        self.assertEqual(extent_key([800],[800]),840)
        self.assertEqual(group_key([0,255,576,799]),(2,2))
        for lengths in ([256,780],[1,575],[1,800],[1,2],[780]):
            self.assertIsNone(group_key(lengths))
        self.assertEqual(route([255,783],{256:1,800:2},{(1,1):3}),('group',(1,1)))
        self.assertEqual(route([255,783],{256:1,800:2},{}),('q1',800))
        self.assertEqual(route([255,783],{256:1},{}),('full',840))
        with self.assertRaises(ValueError):extent_key([839],[])
    def test_stress_is_committed_guard_decision(self):
        e=dict(key=[2,5,130,'gather'],graph=True,request_ids=['a'],offsets=[5])
        d=dict(source='padded-verify',offset=5,fast=[4],committed=[4],margins=[.015625,0.],
               q1_recheck={'token':4,'margin':.25},serial_checked=False)
        self.assertEqual(len(risk_rows([e],{'a':[d]},graph_only=True)),1)
        d['margins']=[1.,0.] # uncommitted/padding margin must not count
        self.assertEqual(risk_rows([e],{'a':[d]}),[])
        d['margins']=[0.,1.];e['graph']=False
        self.assertEqual(risk_rows([e],{'a':[d]},graph_only=True),[])
        self.assertEqual(len(risk_rows([e],{'a':[d]})),1)
    def test_selection_actual_archive_and_limits(self):
        paths,prior,prev,n9,cases,provenance,fp=select_history()
        self.assertEqual(len(cases),25);self.assertEqual(len(prior['oracle_tie_audit']),20)
        labels=stress_labels(n9);self.assertEqual(len(labels),3)
        self.assertTrue(any(f.endswith('104729') for f in labels))
        self.assertTrue(any(f.startswith('pressure') for f in labels))
        base=n9['selection'];plan=make_plan(n9['audit'],base,{})
        self.assertEqual(plan['q1_keys'],[544,576,800])
        self.assertEqual(len(plan['verify_keys']),7)
        self.assertEqual(len(plan['group_keys']),4)
        self.assertEqual(sum(plan['counts'][label('group',k)] for k in plan['group_keys']),23)
        records={label('q1',k):record('q1',k,[4,4,4,4] if k==544 else [3,3,3,3]) for k in plan['q1_keys']}
        records.update({label('verify',k):record('verify',k,[4,4,4,4]) for k in plan['verify_keys']})
        selected=select_coverage(plan,records,base)
        self.assertIn(544,selected['q1_keys']);self.assertNotIn(576,selected['q1_keys'])
        self.assertEqual(len(selected['verify_keys']),23)
        grouped={label('group',k):record('group',k,[5,5,5,5],exact=i!=0) for i,k in enumerate(plan['group_keys'])}
        result=select_grouped(plan,grouped,selected)
        self.assertEqual(len(result['group_keys']),3)
        self.assertFalse(result['decisions'][-4]['selected'])
        with self.assertRaises(ValueError):select_coverage(plan,{},base)
    def test_robust_gain(self):
        self.assertFalse(decide('verify',[2,5,130,'gather'],record('verify',[2,5,130,'gather'],[0,0,15,15]),1)['qualified'])
        self.assertFalse(decide('q1',544,record('q1',544,[5]*4,exact=False),1)['qualified'])
    def test_cli(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'out.json';a=parse_args(['--out',str(path)])
            self.assertTrue(a.canary.is_file());self.assertTrue(a.inputs.is_file())
            with redirect_stderr(StringIO()),self.assertRaises(SystemExit):parse_args(['--out',str(path),'--stage','benchmark'])
            path.write_text('{}')
            with redirect_stderr(StringIO()),self.assertRaises(SystemExit):parse_args(['--out',str(path)])
    def test_guard_exposure_requires_same_heldout_decision(self):
        keys=case_labels();f='burst-seed104729'
        refs={k:{'r':[1,2]} for k in keys}
        def row(k):
            return dict(exact=True,errors=[],result=dict(token_ids=refs[k]),audit=dict(complete=True),
                f10_checks={'ok':True},stats=dict(f9_q1_events=[dict(route=['q1',256],graph=True)],
                    f9_verify_events=[],f10_decision_trace={}))
        rows={k:row(k) for k in keys};baseline={k:row(k) for k in keys}
        e=dict(key=[2,5,130,'gather'],graph=True,request_ids=['r'],offsets=[1])
        d=dict(source='padded-verify',offset=1,fast=[2],committed=[2],margins=[0.],
               q1_recheck={'token':2,'margin':.25},serial_checked=False)
        rows[f]['stats'].update(f9_verify_events=[e],f10_decision_trace={'r':[d]})
        risk=risk_rows([e],{'r':[d]});mine={f:dict(risks=risk)}
        extra={f:dict(exact=True,graph_risks=risk)}
        ties=[dict(exact=True,f9_q1_exposed=True) for _ in range(20)]
        selection=dict(q1_keys=[256],verify_keys=[e['key']],group_keys=[])
        g=numerical_gate(rows,refs,ties,selection,[f],baseline,mine,extra)
        self.assertTrue(g['passed']);self.assertTrue(g['verify_tie_exposure_ok'])
        self.assertTrue(g['stress_qualification_ok'])
        d['margins']=[.015625] # still risky, but no longer the same mined decision
        g=numerical_gate(rows,refs,ties,selection,[f],baseline,mine,extra)
        self.assertFalse(g['verify_tie_exposure_ok'])
        rows[f]['stats']['q1_recheck_rows']=1
        self.assertFalse(numerical_gate(rows,refs,ties,selection,[f],baseline,mine,extra)['numerical_recovery_ok'])
    def test_summary_keeps_all_strict_gates(self):
        refs={f:{'r':[1]} for f in FAMILIES}
        def row(f,arm):
            base=arm==FROZEN;candidate=arm in (A,B,COVERAGE)
            ms=1000. if base else 950. if not candidate else 800.
            gap=100. if base else 94. if not candidate else 80.
            return dict(exact=True,errors=[],result=dict(token_ids=refs[f]),
                host_timing=dict(complete=True,gc_control_ok=True,wall_ms=ms,process_cpu_ms=ms,main_thread_cpu_ms=ms),
                metrics=dict(p95_ttft_ms=ms,makespan_ms=ms*2,p95_worst_gap_ms=gap,peak_allocated_mib=1000),
                gpu_telemetry=dict(peak_reserved_mib=1050),stats=dict(graph_decode_calls=20,f9_q1_graph_calls=18))
        mem={f:{a:row(f,a) for a in (FROZEN,F9,COVERAGE)} for f in FAMILIES}
        m=memory_summary(mem,refs,COVERAGE);self.assertTrue(m['passed'])
        rounds={f:[dict(order=order_for_round(i),arms={a:row(f,a) for a in ARMS}) for i in range(8)] for f in FAMILIES}
        gate=dict(passed=True,q1_tie_exposure=True,verify_tie_exposure_ok=True,all_selected_shapes_exercised=True,numerical_recovery_ok=True,stress_qualification_ok=True)
        s=benchmark_summary(rounds,refs,m,COVERAGE,gate)
        self.assertTrue(s['qualified']);self.assertEqual(s['optimized_q1_fraction'],.9)
        gate['verify_tie_exposure_ok']=False
        self.assertFalse(benchmark_summary(rounds,refs,m,COVERAGE,gate)['qualified'])
        gate['verify_tie_exposure_ok']=True
        rounds['pressure'][0]['arms'][A]['stats']['q1_recheck_rows']=1
        self.assertFalse(benchmark_summary(rounds,refs,m,COVERAGE,gate)['recovery_ok'])

if __name__=='__main__':unittest.main()
