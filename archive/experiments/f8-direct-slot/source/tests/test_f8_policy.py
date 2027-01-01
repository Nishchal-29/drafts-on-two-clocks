"""CPU policy tests: historical evidence, slot qualification, E2E decisions."""
from copy import deepcopy
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phase_f8_qualify import ROOT, parse_args, select_history, archive_f7_fingerprints, historical_fingerprints
from src.execution.f5s_policy import case_labels
from src.execution.f8_policy import (ARMS, FROZEN, SELECTIVE, DIRECT, DIRECT_A, DIRECT_B,
    MEMORY_VARIANTS, FAMILIES, CRITICAL_SHAPES, REQUIRED_CHECKS, PROBE_ARMS, critical_plan,
    probe_order, select_direct, numerical_gate, order_for_round, standalone_memory_summary, benchmark_summary)


class F8PolicyTests(unittest.TestCase):
    def test_cli_pinned_loader_arguments(self):
        # Reproduce the notebook invocation without --canary or --inputs.
        # The loader must receive the pinned defaults, not a missing attribute.
        with TemporaryDirectory() as d:
            output=Path(d)/'f8.json'
            command=['--stage','all','--out',str(output),'--trials','8',
                     '--probe-trials','6','--cooldown-s','1.5']
            args=parse_args(command)
            self.assertEqual(args.canary,ROOT/'public-oracle.json')
            self.assertEqual(args.inputs,ROOT/'public-inputs.json')
            self.assertTrue(args.canary.is_file())
            self.assertTrue(args.inputs.is_file())
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(command+['--canary',str(Path(d)/'unverified.json')])
            output.write_text('{}',encoding='utf-8')
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(command)

    def plan(self):
        return dict(keys=[list(k) for k in CRITICAL_SHAPES],slots=list(range(8)),max_graphs=24)

    def probe(self,gain=(8.,4.,1.)):
        rows=[]
        for key,g in zip(CRITICAL_SHAPES,gain):
            checks=[dict(slot=s,**{a:dict.fromkeys(REQUIRED_CHECKS,True) for a in ('dynamic','direct')}) for s in range(8)]
            timings=[]
            for i in range(6):
                timings.append(dict(index=i,slot=i,order=probe_order(i),
                    eager=dict(wall_ms=50.,cuda_event_ms=49.,token=11),
                    dynamic=dict(wall_ms=47.,cuda_event_ms=46.,token=11),
                    direct=dict(wall_ms=50.-g,cuda_event_ms=49.-g,token=11)))
            rows.append(dict(key=list(key),checks=checks,timings=timings))
        return rows

    def test_real_history_and_critical_plan(self):
        paths,prior,previous,cases,provenance=select_history()
        plan=critical_plan(previous)
        self.assertEqual(len(cases),25)
        self.assertEqual(len(prior['oracle_tie_audit']),20)
        self.assertEqual(plan['keys'],[list(k) for k in CRITICAL_SHAPES])
        self.assertEqual(plan['slots'],list(range(8)))
        self.assertTrue(all(n==4 for n in plan['pressure_counts'].values()))
        self.assertTrue(provenance['used_as_historical_plan_only'])

    def test_archive_probe_only_exception(self):
        fp=dict(historical={'source':'old'},new_sources={'phase_f7_probe.py':'local','src/phase_f7.py':'unchanged'})
        archived=deepcopy(fp); archived['new_sources']['phase_f7_probe.py']='archive'
        expected,prov=archive_f7_fingerprints(fp,archived)
        self.assertEqual(expected,archived); self.assertTrue(prov['changed'])
        archived['new_sources']['src/phase_f7.py']='other'
        with self.assertRaises(ValueError): archive_f7_fingerprints(fp,archived)

    def test_selection_exact_every_slot(self):
        rows=self.probe()
        selected=select_direct(rows,self.plan())
        self.assertEqual(selected['keys'],[list(k) for k in CRITICAL_SHAPES[:2]])
        self.assertEqual(selected['graph_count'],16)
        self.assertTrue(selected['critical_shape_qualified'])
        rows[0]['checks'][7]['direct']['exact_k']=False
        selected=select_direct(rows,self.plan())
        self.assertEqual(selected['keys'],[list(CRITICAL_SHAPES[1])])
        rows[1]['checks'].pop()
        with self.assertRaises(ValueError): select_direct(rows,self.plan())

    def test_exploratory_fallback_and_no_inexact_shapes(self):
        rows=self.probe((1.,2.,-1.))
        s=select_direct(rows,self.plan())
        self.assertEqual(s['mode'],'exploratory-only')
        self.assertEqual(s['keys'],[list(CRITICAL_SHAPES[1])])
        for r in rows: r['checks'][0]['direct']['exact_v']=False
        self.assertEqual(select_direct(rows,self.plan())['mode'],'no-exact-shapes')
        self.assertEqual(select_direct(rows,self.plan())['keys'],[])

    def test_probe_and_benchmark_order(self):
        for pos in range(3):
            self.assertEqual({probe_order(i)[pos] for i in range(3)},set(PROBE_ARMS))
        for pos in range(4):
            self.assertEqual({order_for_round(i)[pos] for i in range(4)},set(ARMS))

    def test_full_numerical_proof_requires_direct_exposure_and_ties(self):
        refs={k:{'r':[1]} for k in case_labels()}
        rows={k:dict(exact=True,errors=[],result=dict(token_ids=v),audit=dict(complete=True),
                     f8_checks={'ok':True},stats={'f8_direct_graph_events':[]}) for k,v in refs.items()}
        sel=select_direct(self.probe(),self.plan())
        ties=[dict(exact=True) for _ in range(20)]
        self.assertFalse(numerical_gate(rows,refs,ties,sel)['passed'])
        rows['pressure']['stats']['f8_direct_graph_events']=[dict(old=o,chunk=q,final=f) for o,q,f in map(tuple,sel['keys'])]
        self.assertTrue(numerical_gate(rows,refs,ties,sel)['passed'])
        ties[0]['exact']=False
        self.assertFalse(numerical_gate(rows,refs,ties,sel)['passed'])

    def fixture(self):
        refs={f:{'r':[1,2]} for f in FAMILIES}
        def row(f,arm):
            direct=arm in (DIRECT,DIRECT_A,DIRECT_B)
            base=arm==FROZEN
            ttft=1000. if base else 900. if not direct else 850.
            worst=95. if base else 90. if not direct else 80.
            peak=1000. if base else 980. if not direct else 990.
            return dict(exact=True,errors=[],result=dict(token_ids=refs[f]),
                host_timing=dict(complete=True,gc_control_ok=True,wall_ms=ttft,process_cpu_ms=ttft,main_thread_cpu_ms=ttft),
                metrics=dict(p95_ttft_ms=ttft,makespan_ms=ttft*2,p95_worst_gap_ms=worst,peak_allocated_mib=peak),
                gpu_telemetry=dict(peak_reserved_mib=peak+50),
                stats=dict(f8_direct_graph_calls=4 if direct and f=='pressure' else 0,
                           q1_recheck_calls=0,q1_recheck_rows=0,serial_target_calls=0))
        memory={f:{v:row(f,v) for v in MEMORY_VARIANTS} for f in FAMILIES}
        rounds={f:[dict(order=order_for_round(i),arms={a:row(f,a) for a in ARMS})
                   for i in range(8)] for f in FAMILIES}
        return refs,memory,rounds

    def test_memory_and_full_gate(self):
        refs,rows,rounds=self.fixture()
        mem=standalone_memory_summary(rows,refs)
        self.assertTrue(mem['passed'])
        self.assertEqual(mem['comparisons'][1]['allocated_delta_mib'],10.)
        self.assertEqual(mem['comparisons'][1]['reserved_delta_mib'],10.)
        sel=select_direct(self.probe(),self.plan())
        summary=benchmark_summary(rounds,refs,mem,True,sel)
        self.assertTrue(summary['qualified'])
        self.assertEqual(len(summary['comparisons']),21)
        self.assertFalse(summary['auto_promoted'])
        rows['pressure'][DIRECT]['gpu_telemetry']['peak_reserved_mib']+=50.
        self.assertFalse(standalone_memory_summary(rows,refs)['passed'])

    def test_noisy_or_inexact_still_outputs_comparisons(self):
        refs,rows,rounds=self.fixture(); mem=standalone_memory_summary(rows,refs)
        sel=select_direct(self.probe(),self.plan())
        for r in rounds['burst']: r['arms'][DIRECT_B]['metrics']['p95_ttft_ms']=1250.
        s=benchmark_summary(rounds,refs,mem,True,sel)
        self.assertTrue(s['complete']); self.assertFalse(s['aa_passed']); self.assertFalse(s['qualified'])
        self.assertEqual(len(s['comparisons']),21)
        refs,rows,rounds=self.fixture()
        rounds['pressure'][0]['arms'][DIRECT_A]['stats']['q1_recheck_calls']=1
        self.assertFalse(benchmark_summary(rounds,refs,mem,True,sel)['recovery_ok'])
        explored=select_direct(self.probe((1.,2.,-1.)),self.plan())
        self.assertFalse(benchmark_summary(rounds,refs,mem,True,explored)['qualified'])


if __name__=='__main__': unittest.main()
