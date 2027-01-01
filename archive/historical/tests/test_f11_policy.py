"""CPU-only F.11 routing, archive, evidence and promotion checks."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from phase_f11_qualify import select_history,parse_args
from src.execution.f11_policy import *

def record(gains,exact=True):
    return dict(states=[dict(exact_tokens=exact,exact_kv=exact,exact_margins=True,logical_lengths=True,output_owned=True,
             pairs=[dict(order=list(probe_order(i)),reference=dict(wall_ms=40+g,event_ms=40+g),
                 candidate=dict(wall_ms=40,event_ms=40)) for i,g in enumerate(gains)])])

class F11Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths,cls.prior,cls.prev,cls.n,cls.cases,_,_=select_history()
        cls.plan=make_plan(cls.n['numerical'][BASE],set(map(tuple,cls.prev['selection']['keys'])),cls.n['selections'][BASE])
    def test_actual_archive(self):
        self.assertEqual(len(self.cases),25)
        self.assertEqual(len(self.prior['oracle_tie_audit']),20)
        self.assertEqual(len(self.plan['prefills']),7)
        self.assertEqual(sum(self.plan['counts'][prefill_key(k)] for k in self.plan['prefills']),30)
        self.assertEqual(sum(self.plan['counts'][k] for k in self.plan['routes']),101)
        self.assertIn(list(CRITICAL),self.plan['prefills'])
        self.assertEqual(self.plan['counts']['full:4:4'],2)
    def test_routes(self):
        self.assertTrue(eligible_shape(CRITICAL))
        self.assertFalse(eligible_shape((600,256,True)))
        self.assertFalse(eligible_shape((0,512,False)))
        self.assertEqual(ordinary_route([100,770],[256,544],[(1,1)]),'group:1:1')
        self.assertEqual(ordinary_route([200]*4+[780]*4,[256,544],[(4,3)]),'full:4:4')
        self.assertIsNone(ordinary_route([800],[256,544],[]))
        self.assertEqual(choices_for('q1:256'),['uniform:256'])
    def test_selection_is_independent(self):
        plan=self.plan
        records={prefill_key(k):record([2]*8) for k in plan['prefills']}
        records.update({probe_name(k,c):record([3]*4,exact=False) for k in plan['routes'] for c in choices_for(k)})
        selected=select(plan,records)
        self.assertEqual(set(selected['variants']),{PREFILL})
        self.assertEqual(len(selected['variants'][PREFILL]['prefills']),7)
        records[probe_name('q1:256','uniform:256')]=record([3]*4)
        selected=select(plan,records)
        self.assertEqual(set(selected['variants']),{PREFILL,FOLDED,COMBINED})
        self.assertEqual(choose_candidate({PREFILL:{'passed':True},COMBINED:{'passed':False}},selected,plan),PREFILL)
        del records[prefill_key(CRITICAL)]
        with self.assertRaises(ValueError):select(plan,records)
    def test_tail_and_robustness(self):
        self.assertTrue(decision(record([.1,.1,.1,.1,.1,3,3,3]),critical=True)['qualified'])
        self.assertFalse(decision(record([3]*8,False),critical=True)['qualified'])
        self.assertFalse(decision(record([0,0,0,10]))['qualified'])
        with self.assertRaises(ValueError):decision(record([2]*4),critical=True)
    def test_numerical_exposure_and_recovery(self):
        refs={'x':{'r':[1]}}
        row=dict(exact=True,errors=[],result={'token_ids':refs['x']},f11_checks={'routes':True},
                 stats={'prefill_graph_events':[dict(old=528,chunk=240,final=True)],
                        'f9_q1_events':[dict(f11_route='q1:256',f11_folded='uniform:256')]})
        g={k:True for k in ('passed','tie_targets_exact','q1_tie_exposure','all_selected_shapes_exercised',
                            'verify_tie_exposure_ok','numerical_recovery_ok','stress_qualification_ok')}
        sel=dict(prefills=[list(CRITICAL)],folded={'q1:256':'uniform:256'})
        self.assertTrue(numerical_gate({'x':row},refs,sel,g)['passed'])
        row['stats']['f9_q1_events']=[]
        self.assertFalse(numerical_gate({'x':row},refs,sel,g)['passed'])
    def test_benchmark_gate(self):
        refs={f:{'r':[1]} for f in FAMILIES}
        def row(f,value):
            metrics={'makespan_ms':value,'p95_ttft_ms':value}
            if f=='pressure':metrics['p95_worst_gap_ms']=value/10
            return dict(exact=True,errors=[],result={'token_ids':refs[f]},metrics=metrics,
                host_timing=dict(complete=True,gc_control_ok=True,wall_ms=value,process_cpu_ms=value,main_thread_cpu_ms=value),
                stats=dict(graph_decode_calls=10,f11_optimized_q1_calls=10))
        rounds={f:[dict(order=order_for_round(i),arms={FROZEN:row(f,1000),BASE:row(f,900),A:row(f,800),B:row(f,800)})
                   for i in range(8)] for f in FAMILIES}
        gate=dict(passed=True,selected_shapes_exercised=True,inherited=dict(numerical_recovery_ok=True,
            stress_qualification_ok=True,q1_tie_exposure=True,verify_tie_exposure_ok=True))
        result=benchmark_summary(rounds,refs,dict(complete=True,passed=True),PREFILL,gate)
        self.assertTrue(result['qualified'])
        # Canonical cold TTFT can regress vs frozen without hiding the reported comparison.
        for r in rounds['cold-no-prefix']:
            r['arms'][FROZEN]['metrics']['p95_ttft_ms']=700
        result=benchmark_summary(rounds,refs,dict(complete=True,passed=True),PREFILL,gate)
        self.assertTrue(result['qualified'])
        for r in rounds['cold-no-prefix']:
            r['arms'][FROZEN]['metrics']['makespan_ms']=790
        result=benchmark_summary(rounds,refs,dict(complete=True,passed=True),PREFILL,gate)
        self.assertFalse(result['qualified'])
        self.assertFalse(result['cold_makespan_no_regression'])
    def test_latin_square_and_cli(self):
        for i in range(4):self.assertEqual(set(order_for_round(i)),set(ARMS))
        for arm in ARMS:self.assertEqual({order_for_round(i).index(arm) for i in range(4)},set(range(4)))
        with TemporaryDirectory() as d:
            out=Path(d)/'new.json'
            self.assertEqual(parse_args(['--out',str(out)]).stage,'all')
            out.touch()
            with self.assertRaises(SystemExit):parse_args(['--out',str(out)])

if __name__=='__main__':unittest.main()
