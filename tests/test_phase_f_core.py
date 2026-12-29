"""Dependency-free Phase F policy, prefix planning and result gate tests."""
import unittest

from src.execution.prefix_plan import plan_insertion
from src.execution.phase_f_config import (CONTROL, FROZEN, Options, options, case_labels,
                                          fusion_screen, exact_variants, replay_screen)


class TestPhaseFCore(unittest.TestCase):
    def test_frozen_base_and_independent_ablations(self):
        self.assertEqual(options(FROZEN), Options())
        self.assertEqual(options(CONTROL), Options())
        self.assertEqual(options('phase-f1-logits'), Options(selective_logits=True))
        self.assertEqual(options('phase-f1-prefix'), Options(batched_prefix=True))
        self.assertEqual(options('phase-f1-early-emit'), Options(emit_before_copy=True))
        self.assertEqual(options('phase-f2-fused', 'phase-f1-combined'), Options(True, True, True, 'both'))
        self.assertEqual(options('phase-f2-qkv'), Options(fusion='qkv'))

    def test_strict_eleven_cases(self):
        names = case_labels('gate')
        self.assertEqual(len(names), 11)
        self.assertEqual(len(set(names)), 11)
        self.assertIn('pressure-seed2026', names)

    def test_prefix_plan_partial_and_capacity(self):
        prompt = list(range(65))
        children = {(-1, tuple(prompt[:16])): 2}
        entries = plan_insertion(children, 3, 5, 16, prompt, 51)
        self.assertEqual(entries, [((2, tuple(prompt[16:32])), 3, 16),
                                   ((3, tuple(prompt[32:48])), 4, 32)])
        self.assertEqual(len(children), 1)  # planning doesn't publish
        self.assertEqual(plan_insertion(children, 5, 5, 16, prompt, 65), [])
        self.assertEqual(plan_insertion(children, 3, 5, 16, prompt, 15), [])

    def test_prefix_plan_branch(self):
        p = list(range(48))
        children = {(-1, tuple(p[:16])): 0, (0, tuple(p[16:32])): 1}
        altered = p[:18] + [99]*30
        rows = plan_insertion(children, 2, 8, 16, altered, 48)
        self.assertEqual([x[1:] for x in rows], [(2, 16), (3, 32)])
        self.assertEqual(rows[1][0][0], 2)

    def test_screen_3_percent_and_graph_regression(self):
        candidate = 'phase-f2-qkv'
        report = dict(complete=True, rows=[])
        for op, q in [('intermediate_prefill', 256), ('final_prefill', 512), ('eager_verify', 5), ('q1_graph', 1)]:
            common = dict(operation=op, batch=4, context=128, query=q)
            report['rows'] += [{**common, 'variant': FROZEN, 'wall_ms': 100},
                               {**common, 'variant': candidate, 'wall_ms': 95}]
        self.assertTrue(fusion_screen(report, FROZEN, candidate)['eligible'])
        report['rows'][-1]['wall_ms'] = 104
        self.assertFalse(fusion_screen(report, FROZEN, candidate)['eligible'])
        report['rows'].pop()
        self.assertFalse(fusion_screen(report, FROZEN, candidate)['eligible'])

    def test_incomplete_and_inexact_not_promoted(self):
        def group(exact=True):
            return dict(trials=[{}], metrics=[{'exact_request_fraction': float(exact)}],
                        internal_stats=[{}], errors=[[]], exceptions=[])
        candidate = 'phase-f1-combined'
        report = dict(settings=dict(variants=[FROZEN, candidate], trials=1,
                                    case_labels=['canary', 'pressure']),
                      workloads={'canary': {FROZEN: group(), candidate: group()},
                                 'pressure': {FROZEN: group(), candidate: group(False)}})
        self.assertEqual(exact_variants(report), [FROZEN])
        report['workloads']['pressure'][candidate] = group()
        self.assertEqual(exact_variants(report), [FROZEN, candidate])
        report['workloads']['pressure'][candidate]['trials'].clear()
        self.assertEqual(exact_variants(report), [FROZEN])

    def test_fused_reference_parity_and_process_exit_required(self):
        candidate = 'phase-f2-qkv'
        group = dict(trials=[{}], metrics=[{'exact_request_fraction': 1.}],
                     internal_stats=[{}], errors=[[]], exceptions=[])
        report = dict(settings=dict(variants=[candidate], trials=1, case_labels=['canary']),
                      workloads={'canary': {candidate:group}},
                      workers={candidate:dict(returncode=0, reference_parity={})})
        self.assertEqual(exact_variants(report), [])
        report['workers'][candidate]['reference_parity'] = {'canary':[]}
        self.assertEqual(exact_variants(report), [candidate])
        report['workers'][candidate]['returncode'] = 1
        self.assertEqual(exact_variants(report), [])

    def test_replay_screen_requires_both_clocks(self):
        v = 'phase-f1-combined'
        def group(ttft, gap, makespan):
            metric = dict(exact_request_fraction=1., p95_ttft_ms=ttft, p95_worst_gap_ms=gap, makespan_ms=makespan)
            return dict(trials=[{}], metrics=[metric], internal_stats=[{}], errors=[[]], exceptions=[])
        data = dict(settings=dict(variants=[FROZEN,v], trials=1, case_labels=['burst','pressure']),
                    workloads={'burst':{FROZEN:group(100,None,200),v:group(90,None,190)},
                               'pressure':{FROZEN:group(100,100,200),v:group(90,104,190)}})
        self.assertFalse(replay_screen(data, FROZEN, v)['eligible'])
        data['workloads']['pressure'][v] = group(90,101,190)
        self.assertTrue(replay_screen(data, FROZEN, v)['eligible'])


if __name__ == '__main__':
    unittest.main()
