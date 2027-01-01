"""CPU-only F.7 policy / historical proof / benchmark regression tests."""
from collections import Counter
from copy import deepcopy
import unittest

from phase_f7_qualify import select_previous
from src.execution.f7_policy import (ARMS, FROZEN, GRAPH, SELECTIVE, BUDGETED, BUDGETED_A, BUDGETED_B,
    VARIANTS, FAMILIES, Segment, candidate_plan, eligible_shape, select_shapes, pair_decision,
    peek_prefix_tokens, order_for_round, numerical_gate, benchmark_summary)


class F7PolicyTests(unittest.TestCase):
    def test_historical_checkpoint_and_candidates(self):
        _,_,prior,previous,cases=select_previous()
        self.assertEqual(len(cases),25)
        self.assertEqual(len(prior['oracle_tie_audit']),20)
        plan=candidate_plan(previous['numerical'])
        self.assertEqual(len(plan['keys']),17)
        self.assertEqual(Counter(k[1] for k in plan['keys']),{128:11,112:1,16:5})
        self.assertTrue(all(eligible_shape(k) for k in plan['keys']))
        for k in [(0,16,False),(0,112,False),(16,256,False),(272,240,True),(800,128,True),(0,128,1)]:
            self.assertFalse(eligible_shape(k))

    def test_shape_selection_rejects_drift_and_slow_shapes(self):
        def row(key, gains, exact=True):
            checks=dict.fromkeys(('exact_token','exact_k','exact_v','neighbor_k_unchanged','neighbor_v_unchanged','logical_length','output_owned'),True)
            return dict(key=key,exact=exact,checks=[checks.copy(),checks.copy()],timings=[
                dict(eager=dict(wall_ms=30+g,cuda_event_ms=30+g,token=11),graph=dict(wall_ms=30,cuda_event_ms=29,token=11))
                for g in gains])
        probe=[row([0,128,False],[8,9,7]),row([128,128,True],[4,5,-1]),
               row([0,16,True],[0,1,2]),row([16,112,True],[9,9,9],False)]
        s=select_shapes(probe)
        self.assertEqual(s['keys'],[[0,128,False],[128,128,True]])
        self.assertEqual(s['costs_ms']['0:128:intermediate'],30)
        self.assertEqual([r['reason'] for r in s['decisions']],['selected','selected','insufficient-gain','inexact'])
        with self.assertRaises(ValueError): select_shapes([row([0,128,False],[1,2])])

    def test_read_only_prefix_peek(self):
        prompt=list(range(33)); children={(-1,tuple(prompt[:16])):0,(0,tuple(prompt[16:32])):1}
        before=deepcopy(children)
        self.assertEqual(peek_prefix_tokens(children,16,prompt),32)
        self.assertEqual(peek_prefix_tokens(children,16,prompt[:32]),16)
        self.assertEqual(peek_prefix_tokens(children,16,[999]*33),0)
        self.assertEqual(children,before)

    def test_pair_deadline_and_pending_gpu(self):
        a=Segment('a',0,128,False,True); b=Segment('a',128,128,True,True)
        def check(**kw):
            return pair_decision(a,b,**{**dict(active_rows=1,age_ms=1.,pending_first_ms=22.,
                                         second_ms=28.,q1_ms=32.),**kw})
        self.assertEqual(check(),('accept-active',92.))
        self.assertEqual(check(pending_first_ms=29.)[0],'deadline')
        self.assertEqual(check(age_ms=5.)[0],'deadline')
        self.assertEqual(check(q1_ms=40.)[0],'deadline')
        self.assertEqual(check(active_rows=0,pending_first_ms=80.)[0],'accept-idle')
        self.assertEqual(check(speculative=True)[0],'verify-or-recheck')
        self.assertEqual(check(rechecked=True)[0],'verify-or-recheck')
        self.assertEqual(check(second_ms=None)[0],'unmeasured-shape-or-age')
        self.assertEqual(check(age_ms=None)[0],'unmeasured-shape-or-age')

    def test_fifo_pair_types(self):
        def check(a,b):
            return pair_decision(a,b,active_rows=0,age_ms=0.,pending_first_ms=1.,second_ms=1.,q1_ms=35.)[0]
        a=Segment('a',112,16,True,False); b=Segment('b',16,112,True,False)
        self.assertEqual(check(a,b),'accept-idle')
        self.assertEqual(check(a,None),'no-unfinished')
        self.assertEqual(check(a,Segment('b',0,128,False,True)),'cross-request-ineligible')
        self.assertEqual(check(Segment('a',16,256,False,False),b),'cross-request-ineligible')
        self.assertEqual(check(Segment('a',0,128,False,True),Segment('a',128,16,True,True)),'same-request-ineligible')
        self.assertEqual(check(Segment('a',0,128,False,True),Segment('a',256,128,True,True)),'same-request-ineligible')

    def test_balanced_orders(self):
        orders=[order_for_round(i) for i in range(8)]
        for o in orders:
            self.assertEqual(set(o),set(ARMS))
            self.assertEqual(abs(o.index(BUDGETED_A)-o.index(BUDGETED_B)),1)
        self.assertEqual(sum(o.index(BUDGETED_A)<o.index(BUDGETED_B) for o in orders),4)
        four=[list(a for a in o if a!=BUDGETED_B) for o in orders]
        for j in range(4): self.assertEqual(set(o[j] for o in four),set(ARMS)-{BUDGETED_B})

    def test_full_numerical_matrix_requires_both_variants_and_ties(self):
        from src.execution.f5s_policy import case_labels
        refs={label:{'r':[1]} for label in case_labels()}
        rows={v:{k:dict(exact=True,errors=[],result=dict(token_ids=ref),
                        audit=dict(complete=True),stats=dict(prefill_graph_calls=1,f7_pair_steps=1))
                 for k,ref in refs.items()} for v in VARIANTS}
        ties={v:[dict(exact=True) for _ in range(20)] for v in VARIANTS}
        self.assertTrue(numerical_gate(rows,refs,ties)['passed'])
        ties[BUDGETED][0]['exact']=False
        self.assertFalse(numerical_gate(rows,refs,ties)['passed'])
        ties[BUDGETED][0]['exact']=True
        rows[BUDGETED].pop('canary')
        self.assertFalse(numerical_gate(rows,refs,ties)['passed'])

    def fixture(self):
        refs={f:{'r':[1,2]} for f in FAMILIES}
        rounds={}
        for f in FAMILIES:
            rounds[f]=[]
            for i in range(8):
                arms={}
                for arm in ARMS:
                    base=arm in (FROZEN,GRAPH); metric=1000. if base else 850.
                    gap=95. if base else 80.
                    arms[arm]=dict(exact=True,errors=[],result=dict(token_ids=refs[f]),
                        host_timing=dict(complete=True,gc_control_ok=True,wall_ms=metric,process_cpu_ms=metric,main_thread_cpu_ms=metric),
                        metrics=dict(p95_ttft_ms=metric,makespan_ms=metric*2,p95_worst_gap_ms=gap,peak_allocated_mib=1000.),
                        stats=dict(q1_recheck_calls=0,q1_recheck_rows=0,serial_target_calls=0,
                                   f7_pair_steps=int(arm in (BUDGETED_A,BUDGETED_B))))
                rounds[f].append(dict(order=order_for_round(i),arms=arms))
        memory=dict(reference=dict(resident_allocated_mib=10.,resident_reserved_mib=15.),
                    candidate=dict(resident_allocated_mib=5.,resident_reserved_mib=7.))
        return rounds,refs,memory

    def test_benchmark_gate_correct_objective_and_memory(self):
        rounds,refs,mem=self.fixture()
        s=benchmark_summary(rounds,refs,mem,True)
        self.assertTrue(s['qualified']); self.assertFalse(s['auto_promoted'])
        self.assertEqual(len(s['comparisons']),35)
        self.assertEqual(s['memory'][0]['allocated_delta_mib'],5.)
        self.assertTrue(s['paired_execution_observed'])
        # Pressure TTFT gain alone may not qualify: the official primary is gap.
        bad=deepcopy(rounds)
        for r in bad['pressure']:
            for a in (BUDGETED_A,BUDGETED_B): r['arms'][a]['metrics']['p95_worst_gap_ms']=94.
        s=benchmark_summary(bad,refs,mem,True)
        self.assertFalse(s['target_10_percent_both']); self.assertFalse(s['qualified'])
        mem['candidate']['resident_reserved_mib']=50.
        self.assertFalse(benchmark_summary(rounds,refs,mem,True)['memory_ok'])

    def test_reject_regression_recheck_and_noise_but_show_comparisons(self):
        rounds,refs,mem=self.fixture()
        bad=deepcopy(rounds)
        for r in bad['burst']: r['arms'][BUDGETED_B]['metrics']['p95_ttft_ms']=1300.
        s=benchmark_summary(bad,refs,mem,True)
        self.assertTrue(s['complete']); self.assertFalse(s['aa_passed']); self.assertFalse(s['qualified'])
        self.assertEqual(len(s['comparisons']),35)
        bad=deepcopy(rounds)
        bad['cold-no-prefix'][0]['arms'][BUDGETED_A]['result']['token_ids']={'r':[2]}
        self.assertFalse(benchmark_summary(bad,refs,mem,True)['qualified'])
        bad=deepcopy(rounds)
        bad['burst'][0]['arms'][BUDGETED_A]['stats']['serial_target_calls']=1
        self.assertFalse(benchmark_summary(bad,refs,mem,True)['recovery_ok'])
        for group in rounds.values():
            for r in group:
                for a in (BUDGETED_A,BUDGETED_B): r['arms'][a]['stats']['f7_pair_steps']=0
        self.assertFalse(benchmark_summary(rounds,refs,mem,True)['qualified'])


if __name__=='__main__': unittest.main()
