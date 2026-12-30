import unittest
from collections import Counter
from copy import deepcopy

from phase_e_tools import read_json
from phase_f6_prefill_probe import select_f5s, tie_results
from phase_f6_policy import (ARMS, GRAPH_A, GRAPH_B, CANONICAL, FROZEN, FAMILIES,
    benchmark_summary, capture_plan, eligible_shape, numerical_gate, order_for_round)


class F6PolicyTests(unittest.TestCase):
    def test_exact_shape_only(self):
        for k in [(0,128,False),(16,256,False),(272,240,True),(640,128,True)]:
            self.assertTrue(eligible_shape(k))
        for k in [(0,16,True),(0,112,True),(600,256,True),(0,128,1),(-1,128,False),(0,512,False)]:
            self.assertFalse(eligible_shape(k))

    def test_checkpoint_and_full_trace_plan(self):
        prior=read_json(select_f5s())
        plan=capture_plan(prior)
        self.assertEqual(len(plan['keys']),len(set(map(tuple,plan['keys']))))
        for f,n,total in [('burst',11,16),('pressure',25,28),('cold-no-prefix',30,30)]:
            self.assertEqual(plan['exposure'][f]['expected_graph_calls'],n)
            self.assertEqual(plan['exposure'][f]['prefill_calls'],total)
        self.assertTrue(all(eligible_shape(k) for k in plan['keys']))
        rows={k:v['phase-f5s-canonical-logits'] for k,v in prior['workloads'].items()}
        self.assertEqual(len(tie_results(prior,rows,prior['oracle_token_ids'])),20)
        self.assertTrue(all(t['exact'] for t in tie_results(prior,rows,prior['oracle_token_ids'])))
        self.assertFalse(numerical_gate(rows,prior['oracle_token_ids'],[dict(exact=True)])['passed'])

    def test_williams_square(self):
        orders=[order_for_round(i) for i in range(4)]
        for j in range(4): self.assertEqual(set(o[j] for o in orders),set(ARMS))
        adj=Counter((o[j],o[j+1]) for o in orders for j in range(3))
        self.assertEqual(len(adj),12); self.assertEqual(set(adj.values()),{1})

    def fixture(self):
        refs={f:{'r':[1,2]} for f in FAMILIES}; rounds={}
        for f in FAMILIES:
            rounds[f]=[]
            for i in range(8):
                arms={}
                for v in ARMS:
                    graph=v in (GRAPH_A,GRAPH_B)
                    metric=800. if graph else 1000.
                    arms[v]=dict(exact=True,errors=[],result=dict(token_ids=refs[f]),
                        host_timing=dict(complete=True,gc_control_ok=True,wall_ms=metric,process_cpu_ms=metric,main_thread_cpu_ms=metric),
                        metrics=dict(p95_ttft_ms=metric,makespan_ms=metric*2,p95_worst_gap_ms=80. if graph else 90.,
                                     peak_allocated_mib=1000. if graph else 1010.),
                        stats=dict(prefill_calls=10,prefill_graph_calls=10 if graph else 0,
                            q1_recheck_calls=0,q1_recheck_rows=0,serial_target_calls=0))
                rounds[f].append(dict(arms=arms,order=order_for_round(i)))
        return rounds,refs

    def test_qualification_and_memory_correction(self):
        rounds,refs=self.fixture(); summary=benchmark_summary(rounds,refs,10.,5.)
        self.assertTrue(summary['qualified']); self.assertFalse(summary['auto_promoted'])
        self.assertTrue(summary['target_10_percent_both']); self.assertTrue(summary['stretch_15_percent_both'])
        self.assertEqual(summary['memory'][0]['allocated_delta_mib'],0.)
        self.assertFalse(benchmark_summary(rounds,refs,10.,40.)['qualified'])

    def test_noisy_aa_still_reports_comparisons(self):
        rounds,refs=self.fixture()
        for r in rounds['burst']:
            r['arms'][GRAPH_B]['metrics']['p95_ttft_ms']=1100.
        summary=benchmark_summary(rounds,refs,10.)
        self.assertTrue(summary['complete']); self.assertFalse(summary['aa_passed'])
        self.assertFalse(summary['qualified']); self.assertEqual(len(summary['comparisons']),14)

    def test_no_promotion_for_mismatch_or_gap_or_rechecks(self):
        rounds,refs=self.fixture(); bad=deepcopy(rounds)
        bad['burst'][0]['arms'][GRAPH_A]['result']['token_ids']={'r':[1,3]}
        self.assertFalse(benchmark_summary(bad,refs,10.)['timed_exact'])
        bad=deepcopy(rounds); bad['pressure'][0]['arms'][GRAPH_A]['metrics']['p95_worst_gap_ms']=110.
        self.assertFalse(benchmark_summary(bad,refs,10.)['nonregression'])
        bad=deepcopy(rounds); bad['burst'][0]['arms'][GRAPH_A]['stats']['q1_recheck_calls']=1
        self.assertFalse(benchmark_summary(bad,refs,10.)['recovery_ok'])


if __name__=='__main__': unittest.main()
