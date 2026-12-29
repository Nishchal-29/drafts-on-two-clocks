"""CPU-only tests of tie policy, history replay and fail-closed evidence."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.execution.f3r_tie_plan import (guard_action,recheck_accept,history_blocks,
    classify_trace,trace_summary,valid_arm,select_block,guard_screen)


def arm(ms=100.,exact=True,hybrid=True,events=None,trace=None):
    return dict(exact=exact,trials_exact=exact,finite=True,invariants=True,unresolved=[],
                hybrid_steps=int(hybrid),events=events or [],trace=trace or [],
                timing=dict(samples=[dict(full_ms=ms,prompt_ms=ms,worst_gap_ms=ms)]*3))


class TestTiePolicies(unittest.TestCase):
    def test_action_boundaries_and_nonfinite(self):
        for g in ('all','positive','two-stage'):
            self.assertEqual(guard_action(False,0,g),'accept')
            self.assertEqual(guard_action(True,.015625,g),'serial')
            self.assertEqual(guard_action(True,.03125,g),'accept')
            for m in (float('nan'),float('inf'),-1):
                self.assertEqual(guard_action(True,m,g),'serial')
        self.assertEqual(guard_action(True,0,'all'),'serial')
        self.assertEqual(guard_action(True,0,'positive'),'accept')
        self.assertEqual(guard_action(True,0,'two-stage'),'recheck')
        self.assertEqual(guard_action(True,0,'raw'),'accept')
        self.assertTrue(recheck_accept(11,11,0))
        self.assertTrue(recheck_accept(11,11,.0625))
        self.assertFalse(recheck_accept(11,323,0))
        self.assertFalse(recheck_accept(11,11,.015625))
        self.assertFalse(recheck_accept(11,11,math.nan))

    def test_history_block_bounds(self):
        for n in range(1,65):
            for count in range(1,n+1):
                for width in (2,4,8,16,'all'):
                    blocks=history_blocks(count,n,width)
                    self.assertEqual([j for i,k in blocks for j in range(i,k)],list(range(count-1,n-1)))
                    if width!='all':self.assertTrue(all(k-i<=width for i,k in blocks))
        self.assertEqual(history_blocks(1,15,8),[(0,8),(8,14)])
        self.assertEqual(history_blocks(1,15,'all'),[(0,14)])
        with self.assertRaises(ValueError):history_blocks(0,15,8)

    def test_offline_labels_exclude_divergent_prefix(self):
        oracle={'r':[dict(token=11,margin=0.),dict(token=8,margin=.01)]}
        events=[dict(request_id='r',offset=i,exposed=True,fast=dict(token=323,margin=0.)) for i in range(2)]
        classify_trace(events,{'r':[323,323]},oracle)
        self.assertTrue(events[0]['comparable_prefix'])
        self.assertFalse(events[1]['comparable_prefix'])
        s=trace_summary([{'arms':{'raw':{'trace':events}}}],'raw')
        self.assertEqual(s['bins']['zero'],dict(rows=1,disagreements=1))
        self.assertEqual(s['excluded_divergent_prefix'],1)


class TestEvidence(unittest.TestCase):
    def test_block_selection_requires_accepted_and_serial_audit(self):
        event=dict(block=dict(accepted=True,serial_audit=dict(prefix_exact=True,prediction_exact=True,finite=True)))
        fallback=dict(block=dict(accepted=False))
        c=dict(complete=True,arms={'serial':arm(100),'fast':arm(60,events=[event]),
                     'fallback':arm(40,events=[fallback]),'bad':arm(30,events=[dict(block=dict(accepted=True))])})
        self.assertEqual(select_block([c],['fast','fallback','bad'])['selected'],'fast')
        event['block']['serial_audit']['prediction_exact']=False
        self.assertFalse(valid_arm(c['arms']['fast'],blocks=True))
        self.assertIsNone(select_block([c],['fast','fallback','bad'])['selected'])

    def test_guard_gate_zero_disagreement_and_regression(self):
        hist=[]
        for rid in ('drift-05','drift-12'):
            a={'legacy-hybrid-raw':arm(),'legacy-separate-raw':arm(),'adaptive-raw':arm()}
            for g in ('all','positive','two-stage'):
                for policy in ('legacy-hybrid','legacy-separate','adaptive'):a[f'{policy}-{g}']=arm(70)
            hist.append(dict(case_id=rid,complete=True,arms=a))
        arms={'adaptive-raw':arm(70),'separate-raw':arm(100,hybrid=False)}
        for g in ('all','positive','two-stage'):
            arms[f'adaptive-{g}']=arm(70);arms[f'separate-{g}']=arm(100,hybrid=False)
        cases=[dict(case_id='x',complete=True,arms=arms)]
        def screen():return guard_screen(cases,hist,['x'])
        self.assertTrue(screen()['policies']['positive']['pilot_pass'])
        self.assertFalse(screen()['scheduler_authorized'])
        hist[0]['arms']['legacy-hybrid-raw']['trace']=[dict(exposed=True,comparable_prefix=True,
                                                            fast={'margin':0},fast_matches_oracle=False)]
        self.assertFalse(screen()['policies']['positive']['pilot_pass'])
        self.assertTrue(screen()['policies']['all']['pilot_pass'])
        arms['adaptive-all']=arm(120)
        self.assertFalse(screen()['policies']['all']['pilot_pass'])
        self.assertFalse(guard_screen(cases,hist,['x','missing'])['complete'])


class TestRuntimeGuard(unittest.TestCase):
    def test_zero_recheck_before_commit_and_fallback(self):
        from phase_f3r_tie_recovery import TieProbe
        from phase_f3r import totals
        p=TieProbe.__new__(TieProbe)
        p.audit=False;p.limit=.015625;p.tie_guard='two-stage'
        p.torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None))
        p.stats=totals();p.stats.update(zero_rows=0,positive_tight_rows=0,zero_skipped=0,
            tie_rechecks=0,tie_recheck_accept=0,tie_recheck_ms=0.,mixed_guard_rows=0,final_guard_rows=0)
        p.events=[]
        r=SimpleNamespace(hybrid_tainted=True,partition_tainted=False,output_ids=[])
        calls=[]
        p.independent_q1=lambda r:(calls.append('recheck'),dict(token=323,margin=0.))[1]
        p.repair=lambda *a:(calls.append('serial'),42)[1]
        p.record_commit=lambda r,k:calls.append(('commit',k))
        p.check_rows([r],[11],[0.],'q1',[True])
        self.assertEqual(calls,['recheck','serial',('commit',42)])
        calls.clear();p.independent_q1=lambda r:dict(token=11,margin=0.)
        p.check_rows([r],[11],[0.],'q1',[True])
        self.assertEqual(calls,[('commit',11)])
        p.tie_guard='positive';calls.clear()
        p.check_rows([r],[11],[0.],'q1',[True])
        self.assertEqual(calls,[('commit',11)])

    def test_block_never_replays_current_uncommitted_prediction(self):
        from phase_f3r_tie_recovery import TieProbe
        p=TieProbe.__new__(TieProbe);p.block=8
        # Very short history delegates to established serial recovery.
        r=SimpleNamespace(output_ids=[11,12])
        from unittest.mock import patch
        with patch('phase_f3r_adaptive.AdaptiveProbe.repair',return_value=17) as serial:
            self.assertEqual(p.repair(r,99,{},[],.01),17)
            serial.assert_called_once()


if __name__=='__main__':unittest.main()
