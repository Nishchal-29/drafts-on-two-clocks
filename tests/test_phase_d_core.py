"""Dependency-free tests for greedy acceptance and the CPU n-gram index."""
import unittest
from dataclasses import dataclass, field

from src.speculative.ngram import InReplayNGram
from src.speculative.verification import draft_budget, greedy_commit, needs_serial_check, q1_resolves
from phase_d_tools import CommitGuard, telemetry_errors, experiment_configs, sweep_candidates
from types import SimpleNamespace


@dataclass
class Request:
    request_id: str
    prompt_ids: list[int]
    output_tokens: int = 16
    output_ids: list[int] = field(default_factory=list)

    @property
    def remaining_output(self):
        return self.output_tokens - len(self.output_ids)

    @property
    def is_finished(self):
        return self.remaining_output == 0


def observe(index, request, tokens):
    old = len(request.output_ids)
    request.output_ids.extend(tokens)
    index.observe_committed(request, old)


class TestGreedyAcceptance(unittest.TestCase):
    def test_q1_resolution_agreement_confidence_and_nonfinite(self):
        self.assertTrue(q1_resolves(3, 3, 0.0, 0.0625))
        self.assertTrue(q1_resolves(3, 4, 0.125, 0.0625))
        self.assertFalse(q1_resolves(3, 4, 0.015625, 0.0625))
        self.assertFalse(q1_resolves(3, 3, float('nan'), 0.0625))
        self.assertFalse(q1_resolves(3, 3, float('inf'), 0.0625))

    def test_numerical_margin_ignores_uncommitted_tail(self):
        self.assertFalse(needs_serial_check([1.0, 0.0, float('nan')], 1, 0.25))
        self.assertTrue(needs_serial_check([1.0, 0.25], 2, 0.25))
        self.assertTrue(needs_serial_check([0.0], 1, 0.25))
        self.assertTrue(needs_serial_check([float('nan')], 1, 0.25))
        self.assertTrue(needs_serial_check([float('inf')], 1, 0.25))
        self.assertFalse(needs_serial_check([0.0], 1, None))

    def test_all_accept_bonus(self):
        self.assertEqual(greedy_commit([2, 3, 4, 5], [2, 3, 4, 5, 6]), ([2, 3, 4, 5, 6], 4))

    def test_reject_first_middle_last(self):
        for mismatch in range(4):
            draft = [2, 3, 4, 5]
            target = [2, 3, 4, 5, 6]
            target[mismatch] = 0
            with self.subTest(mismatch=mismatch):
                self.assertEqual(greedy_commit(draft, target), (target[:mismatch + 1], mismatch))

    def test_zero_drafts_and_padding(self):
        self.assertEqual(greedy_commit([], [9, 8, 7, 6, 5]), ([9], 0))
        self.assertEqual(greedy_commit([9], [9, 8, 7, 6, 5]), ([9, 8], 1))

    def test_budget_eos_and_max_eight(self):
        self.assertEqual(draft_budget(1), 0)
        self.assertEqual(draft_budget(2), 1)
        self.assertEqual(draft_budget(64, 100), 7)
        self.assertEqual(draft_budget(64, 4), 4)
        self.assertEqual(greedy_commit(list(range(7)), list(range(8))), (list(range(8)), 7))
        with self.assertRaises(ValueError):
            greedy_commit([1, 2], [1, 2])


class TestNGram(unittest.TestCase):
    def test_local_longest_match_and_priority_over_corpus(self):
        p = InReplayNGram()
        donor = Request('donor', [1, 2, 3, 4, 5, 6, 7, 8, 9])
        r = Request('local', [8, 4, 5, 20, 21, 22, 23, 1, 2, 3, 4])
        p.observe_prompt(donor)
        p.observe_prompt(r)
        observe(p, r, [5])
        # Local 2-gram wins even over a longer global 5-gram match.
        self.assertEqual(p.propose(r), [20, 21, 22, 23])
        self.assertEqual(p.get_stats()['ngram_local_hits'], 1)

    def test_global_admitted_prompt_and_local_only_ablation(self):
        for cross in (True, False):
            p = InReplayNGram(cross_request=cross)
            donor = Request('donor', [1, 2, 3, 4, 5, 6, 7])
            r = Request('query', [9, 1, 2])
            p.observe_prompt(donor)
            p.observe_prompt(r)
            observe(p, r, [3])
            self.assertEqual(p.propose(r), [4, 5, 6, 7] if cross else [])
            self.assertEqual(p.get_stats()['ngram_global_hits'], int(cross))

    def test_incremental_continuation_and_completed_donor(self):
        p = InReplayNGram()
        donor = Request('donor', [1, 2, 3], 3)
        query = Request('query', [9, 1, 2], 16)
        p.observe_prompt(donor)
        p.observe_prompt(query)
        observe(p, query, [3])
        self.assertEqual(p.propose(query), [])  # no known continuation yet
        observe(p, donor, [4])
        self.assertEqual(p.propose(query), [4])
        observe(p, donor, [5, 6])
        self.assertEqual(p.propose(query), [4, 5, 6])
        self.assertNotIn('donor', p.local)
        self.assertEqual(p.get_stats()['ngram_observed_output_tokens'], 4)

    def test_short_budget_and_fresh_state(self):
        p = InReplayNGram()
        donor = Request('donor', [1, 2, 3, 4, 5, 6, 7])
        r = Request('q', [1, 2], 3)
        p.observe_prompt(donor)
        p.observe_prompt(r)
        observe(p, r, [3])
        self.assertEqual(p.propose(r, 4), [4])
        observe(p, r, [4])
        self.assertEqual(p.propose(r), [])
        fresh = InReplayNGram()
        self.assertEqual(fresh.corpus, {})
        self.assertEqual(fresh.local, {})
        self.assertIsNot(fresh.corpus, p.corpus)

    def test_bounded_index_and_independent_requests(self):
        p = InReplayNGram(max_global_entries=3)
        r = Request('a', list(range(20)))
        p.observe_prompt(r)
        self.assertEqual(len(p.corpus), 3)
        self.assertGreater(p.global_evictions, 0)
        # A fresh engine with an identical request ID has no inherited state.
        q = Request('a', [100, 101])
        fresh = InReplayNGram()
        fresh.observe_prompt(q)
        observe(fresh, q, [102])
        self.assertEqual(fresh.propose(q), [])


class TestReplayGuards(unittest.TestCase):
    def test_d3_variants_receive_guard_and_graph_config(self):
        variants = ['v0', 'v2', 'phase-c-graph', 'phase-d-verify',
                    'phase-d-ngram-local', 'phase-d-ngram',
                    'phase-d21-fixed', 'phase-d3-graph']
        for command in ('gate', 'bench', 'stress'):
            with self.subTest(command=command):
                args = SimpleNamespace(command=command, variants=variants,
                                       guard_scope='verify', guard_fallback='q1-serial',
                                       logit_margin=0.125, graph_min_batch=1)
                configs = experiment_configs(args)
                self.assertEqual(list(configs), variants)
                for name in variants[:3]:
                    self.assertEqual(configs[name], {'variant': name})
                for name in variants[3:]:
                    expected = dict(variant=name, guard_scope='verify',
                                    guard_fallback='q1-serial', logit_margin=0.125)
                    if name == 'phase-d3-graph':
                        expected['graph_min_batch'] = 1
                    self.assertEqual(configs[name], expected)

    def test_d3_variants_do_not_skip_telemetry(self):
        for name in ('phase-d21-fixed', 'phase-d3-graph'):
            with self.subTest(variant=name):
                graph_calls = int(name == 'phase-d3-graph')
                stats = dict(speculative_batches=1, verify_calls=1, q1_fallback_batches=2,
                             graph_decode_calls=2, decode_calls=3, proposed_before_gate=5,
                             verify_proposed_tokens=4, gated_drafts=1, verify_accepted_tokens=2,
                             verify_input_tokens=10, verify_committed_tokens=4,
                             verify_rolled_back_positions=6, ngram_observed_output_tokens=4,
                             ngram_active_local_indexes=0, ngram_global_entries=0,
                             graph_verify_calls=graph_calls, eager_verify_calls=1-graph_calls,
                             graph_verify_physical_tokens=40*graph_calls, early_emit_tokens=2,
                             recheck_steps=1, prefill_deferred_steps=1)
                token_ids = {'r': [1, 2, 3, 4]}
                self.assertEqual(telemetry_errors(name, stats, token_ids), [])
                stats['prefill_deferred_steps'] = 2
                stats['early_emit_tokens'] = 5
                stats['ngram_global_entries'] = 1
                stats['eager_verify_calls'] += 1
                errors = telemetry_errors(name, stats, token_ids)
                for invariant in ('deferrals_only_on_recheck_steps', 'early_emits_are_verified',
                                  'local_only_has_empty_global_index',
                                  'graph_eager_verify_calls_accounted_for'):
                    self.assertIn({'telemetry_invariant': invariant}, errors)

    def test_sweep_off_deduplicated_and_partial_not_eligible(self):
        args = SimpleNamespace(command='sweep', variants=['phase-c-graph', 'phase-d-ngram'],
                               scopes=['verify', 'verify-history'], margins=[0, 0.0625],
                               fallbacks=['serial', 'q1-serial'])
        configs = experiment_configs(args)
        self.assertEqual(len(configs), 6)
        self.assertEqual(configs['phase-d-ngram|off']['logit_margin'], 0.)
        group = dict(metrics=[{'exact_request_fraction': 1.0}], errors=[[]], exceptions=[])
        data = dict(settings=dict(experiments=configs, case_labels=['canary', 'pressure'], trials=1),
                    workloads={'canary': {name: group for name in configs}})
        self.assertFalse(any(row['all_exact'] for row in sweep_candidates(data)))
        data['workloads']['pressure'] = {name: group for name in configs}
        self.assertTrue(all(row['all_exact'] for row in sweep_candidates(data)))
        data['workloads']['pressure']['phase-c-graph'] = dict(metrics=[], errors=[], exceptions=[])
        self.assertFalse(any(row['all_exact'] for row in sweep_candidates(data)))

    def test_commit_guard_checks_limit_per_request_per_step(self):
        class Engine:
            count = 8

            def step(self, arrivals, emit):
                for i in range(self.count):
                    emit('a', i)
                emit('b', 1)

        engine = Engine()
        guard = CommitGuard(engine)
        out = []
        guard.step([], lambda rid, token: out.append((rid, token)))
        self.assertEqual(len(out), 9)
        guard.step([], lambda *args: None)  # new step resets all counts
        engine.count = 9
        with self.assertRaises(AssertionError):
            guard.step([], lambda *args: None)

    def test_telemetry_rejects_broken_graph_fallback(self):
        stats = dict(speculative_batches=1, verify_calls=1, q1_fallback_batches=2,
                     graph_decode_calls=2, decode_calls=3, proposed_before_gate=5,
                     verify_proposed_tokens=4, gated_drafts=1, verify_accepted_tokens=2,
                     verify_input_tokens=10, verify_committed_tokens=4,
                     verify_rolled_back_positions=6, ngram_observed_output_tokens=4,
                     ngram_active_local_indexes=0, ngram_global_entries=1)
        self.assertEqual(telemetry_errors('phase-d-ngram', stats, {'r': [1, 2, 3, 4]}), [])
        stats['graph_decode_calls'] = 1
        self.assertIn({'telemetry_invariant': 'q1_fallback_uses_graph'},
                      telemetry_errors('phase-d-ngram', stats, {'r': [1, 2, 3, 4]}))



class TestGraphCrossover(unittest.TestCase):
    def test_crossover_requires_all_larger_batches_to_win(self):
        from phase_d3_microbench import BATCHES, choose_threshold
        ratios = dict(zip(BATCHES, (1.2, 0.9, 1.1, 0.8, 0.7)))
        rows = [dict(batch=b, graph_ms=100*r, eager_ms=100) for b, r in ratios.items()]
        self.assertEqual(choose_threshold(rows)[0], 4)
        rows[-1]['graph_ms'] = 110
        self.assertEqual(choose_threshold(rows)[0], 9)


class TestD4Policy(unittest.TestCase):
    def test_prefill_gate_and_coverage_are_distinct(self):
        from src.speculative.policy import speculation_decision
        base = dict(total_drafts=4, proposing_rows=2, batch_size=4,
                    min_batch_drafts=2, has_active_prefill=False, prefill_aware=True,
                    min_draft_coverage=0.35)
        def decide(**overrides):
            return speculation_decision(**{**base, **overrides})
        self.assertEqual(decide(), 'speculate')
        self.assertEqual(decide(has_active_prefill=True), 'active_prefill')
        self.assertEqual(decide(has_active_prefill=True, prefill_aware=False), 'speculate')
        self.assertEqual(decide(proposing_rows=1), 'low_coverage')
        self.assertEqual(decide(proposing_rows=1, min_draft_coverage=0.0), 'speculate')
        self.assertEqual(decide(total_drafts=0, proposing_rows=0), 'no_drafts')
        self.assertEqual(decide(total_drafts=1, proposing_rows=1), 'below_min_drafts')
        self.assertEqual(decide(batch_size=1, proposing_rows=1), 'speculate')

    def test_all_d4_configs_preserve_guard_and_graph_policy(self):
        from src.speculative.policy import D4_VARIANTS, D4_GATED_VARIANTS, D4_GRAPH_MIN_BATCH
        for command in ('gate', 'bench', 'stress'):
            args = SimpleNamespace(command=command, variants=['phase-c-graph', *D4_VARIANTS],
                                   guard_scope='verify', guard_fallback='q1-serial',
                                   logit_margin=0.125, graph_min_batch=1, min_draft_coverage=0.35)
            cfgs = experiment_configs(args)
            for name in D4_VARIANTS:
                cfg = cfgs[name]
                self.assertEqual(cfg['graph_min_batch'], D4_GRAPH_MIN_BATCH.get(name))
                self.assertEqual(cfg['prefill_aware'], name in D4_GATED_VARIANTS)
                self.assertEqual(cfg['min_draft_coverage'], 0.35 if name in D4_GATED_VARIANTS else 0.0)
                self.assertTrue(cfg['early_emit'])
                self.assertFalse(cfg['defer_recheck_prefill'])
                self.assertTrue(cfg['defer_readmitted_recheck_prefill'])
                self.assertEqual(cfg['logit_margin'], 0.125)

    def test_pilot_cli_defaults_use_d4_numerical_policy(self):
        from unittest.mock import patch
        import phase_d_tools
        from src.speculative.policy import D4_VARIANTS
        with patch('sys.argv', ['phase_d_tools.py', 'pilot']), patch.object(phase_d_tools, 'execute') as execute:
            phase_d_tools.main()
        args = execute.call_args.args[0]
        self.assertEqual(args.seed, [729, 2026])
        self.assertEqual(args.trials, 1)
        self.assertEqual(args.variants, ['phase-c-graph', 'phase-d-ngram-local', *D4_VARIANTS])
        self.assertEqual((args.guard_scope, args.guard_fallback, args.logit_margin),
                         ('verify', 'q1-serial', 0.125))

    def test_step_trace_retains_boundary_steps_without_delaying_emit(self):
        from src.speculative.step_trace import ReplayStepTrace
        from phase_d_tools import driver_worst_steady_gap_trace
        now = [0.0]
        trace = ReplayStepTrace(clock=lambda: now[0])
        seen = []
        def emit(rid, token):
            # The timestamp is sampled before this immediately invoked callback.
            seen.append((rid, token, now[0]))
        trace.begin(1, 1)
        now[0] = 0.01
        trace.emit('a', 1, emit)
        now[0] = 0.04
        trace.end()
        trace.begin(2, 0)
        now[0] = 0.06
        trace.emit('a', 2, emit)
        now[0] = 0.07
        trace.emit('a', 3, emit)
        trace.current.update(verify_ms=20.0, was_speculative=True)
        now[0] = 0.09
        trace.end()
        stats = trace.get_stats()
        self.assertEqual(seen, [('a', 1, 0.01), ('a', 2, 0.06), ('a', 3, 0.07)])
        self.assertEqual(stats['worst_step_trace']['step'], 2)
        gap = stats['worst_gap_trace_by_request']['a']
        self.assertAlmostEqual(gap['gap_ms'], 50.0)
        self.assertEqual(gap['previous_step']['step'], 1)
        self.assertEqual(gap['current_step']['verify_ms'], 20.0)
        result = dict(commit_ms={'a': [10.0, 60.0, 70.0]})
        joined = driver_worst_steady_gap_trace(result, [{'request_id': 'a', 'steady': True}], stats)
        self.assertTrue(joined['trace_matches_driver_token_pair'])
        self.assertEqual(joined['driver_gap_ms'], 50.0)
        self.assertEqual(joined['trace']['current_step']['step'], 2)

    def test_d4_telemetry_enforces_graph_and_prefill_gate(self):
        from src.speculative.policy import D4_GRAPH6
        stats = dict(
            speculative_batches=1, verify_calls=1, q1_fallback_batches=2, graph_decode_calls=2,
            decode_calls=3, proposed_before_gate=8, verify_proposed_tokens=4, gated_drafts=4,
            verify_accepted_tokens=2, verify_input_tokens=30, verify_committed_tokens=8,
            verify_rolled_back_positions=22, ngram_observed_output_tokens=4,
            ngram_active_local_indexes=0, ngram_global_entries=0, graph_verify_calls=1,
            eager_verify_calls=0, graph_verify_physical_tokens=40, early_emit_tokens=2,
            recheck_steps=1, prefill_deferred_steps=1, prefill_forced_after_defer=0,
            gate_reason_counts={'speculate': 1, 'active_prefill': 1, 'low_coverage': 1},
            prefill_gated_drafts=2, coverage_gated_drafts=2, early_emit=True,
            defer_recheck_prefill=False, readmit_recheck_deferred_steps=1, prefill_aware=True,
            speculative_with_active_prefill_batches=0, recheck_prefill_same_step=0,
            graph_verify_batch_histogram={6: 1}, graph_min_batch=6, worst_step_trace={'step': 1})
        self.assertEqual(telemetry_errors(D4_GRAPH6, stats, {'r': [1, 2, 3, 4]}), [])
        stats['speculative_with_active_prefill_batches'] = 1
        stats['recheck_prefill_same_step'] = 1
        stats['graph_verify_batch_histogram'] = {5: 1}
        errors = telemetry_errors(D4_GRAPH6, stats, {'r': [1, 2, 3, 4]})
        for invariant in ('no_speculation_with_active_prefill', 'no_speculative_recheck_prefill_collision',
                          'graph_dispatch_respects_threshold'):
            self.assertIn({'telemetry_invariant': invariant}, errors)

class TestD43Policy(unittest.TestCase):
    def test_temporal_gates_run_before_drafts_and_reserve_stage_a(self):
        from src.speculative.policy import temporal_gate_reason, StageALatencyEstimate
        est = StageALatencyEstimate()
        self.assertEqual(est.predicted_gap(0), 85.0)
        base = dict(has_active_prefill=False, previous_step_ran_prefill=False,
                    temporal_mode='latency-aware')
        def gate(**kwargs):
            return temporal_gate_reason(**{**base, **kwargs})
        self.assertEqual(gate(has_active_prefill=True, previous_step_ran_prefill=True), 'active_prefill')
        self.assertEqual(gate(previous_step_ran_prefill=True), 'prefill_cooldown')
        self.assertIsNone(gate(predicted_gap_ms=est.predicted_gap(12)))
        self.assertEqual(gate(predicted_gap_ms=est.predicted_gap(12.01)), 'latency_budget')
        self.assertIsNone(gate(temporal_mode='cooldown', predicted_gap_ms=200))

    def test_emit_age_ignores_non_decoding_and_unknown_rows(self):
        from src.speculative.policy import max_emit_age_ms
        times = {'a': 90., 'b': 95., 'finished': 0., 'prefill': 1.}
        self.assertEqual(max_emit_age_ms(['a', 'b', 'new'], times, 100.), 10.)
        self.assertEqual(max_emit_age_ms(['new'], times, 100.), 0.)

    def test_estimates_are_floored_and_observe_only_real_rechecks(self):
        from src.speculative.policy import StageALatencyEstimate
        est = StageALatencyEstimate()
        est.observe(40.)
        self.assertEqual((est.verify_ms, est.recheck_ms), (50., 35.))
        self.assertEqual((est.verify_samples, est.recheck_samples), (1, 0))
        est.observe(60., 45.)
        self.assertAlmostEqual(est.verify_ms, 52.)
        self.assertAlmostEqual(est.recheck_ms, 37.)
        est.observe(30.)
        self.assertEqual(est.verify_ms, 50.)
        self.assertEqual(est.recheck_ms, 37.)
        self.assertEqual(est.recheck_samples, 1)
        fresh = StageALatencyEstimate()
        self.assertEqual(fresh.predicted_gap(0), 85.)
        self.assertEqual(fresh.verify_samples, 0)

    def test_d43_cli_and_configuration_keep_the_four_way_ablation(self):
        from unittest.mock import patch
        import phase_d_tools
        from src.speculative.policy import D4_GATED, D43_COOLDOWN, D43_LATENCY
        variants = ['phase-c-graph', D4_GATED, D43_COOLDOWN, D43_LATENCY]
        with patch('sys.argv', ['phase_d_tools.py', 'pilot', '--variants', *variants]), patch.object(phase_d_tools, 'execute') as execute:
            phase_d_tools.main()
        args = execute.call_args.args[0]
        self.assertEqual(args.variants, variants)
        self.assertEqual((args.max_draft, args.min_batch_drafts, args.min_draft_coverage), (4, 2, 0.35))
        self.assertEqual((args.guard_scope, args.guard_fallback, args.logit_margin), ('verify', 'q1-serial', 0.125))
        cfg = experiment_configs(args)
        self.assertNotIn('temporal_mode', cfg[D4_GATED])
        for variant, mode in ((D43_COOLDOWN, 'cooldown'), (D43_LATENCY, 'latency-aware')):
            self.assertEqual(cfg[variant]['temporal_mode'], mode)
            self.assertTrue(cfg[variant]['skip_proposals_on_early_gate'])
            self.assertTrue(cfg[variant]['early_emit'])
            self.assertFalse(cfg[variant]['defer_recheck_prefill'])
            self.assertIsNone(cfg[variant]['graph_min_batch'])
        self.assertEqual(cfg[D43_LATENCY]['latency_budget_ms'], 97.)

    def test_d43_telemetry_rejects_invented_drafts_and_budget_overrun(self):
        from src.speculative.policy import D43_LATENCY
        stats = dict(
            speculative_batches=1, verify_calls=1, q1_fallback_batches=3, graph_decode_calls=3,
            decode_calls=4, proposed_before_gate=4, verify_proposed_tokens=4, gated_drafts=0,
            verify_accepted_tokens=2, verify_input_tokens=5, verify_committed_tokens=3,
            verify_rolled_back_positions=2, ngram_observed_output_tokens=4,
            ngram_active_local_indexes=0, ngram_global_entries=0,
            graph_verify_calls=0, eager_verify_calls=1, graph_verify_physical_tokens=0,
            early_emit_tokens=0, recheck_steps=0, prefill_deferred_steps=0, prefill_forced_after_defer=0,
            gate_reason_counts={'speculate': 1, 'active_prefill': 1, 'prefill_cooldown': 1, 'latency_budget': 1},
            prefill_gated_drafts=0, coverage_gated_drafts=0, early_emit=True, defer_recheck_prefill=False,
            readmit_recheck_deferred_steps=0, prefill_aware=True, speculative_with_active_prefill_batches=0,
            recheck_prefill_same_step=0, graph_verify_batch_histogram={}, graph_min_batch=None,
            worst_step_trace={'step': 1}, temporal_mode='latency-aware', proposal_skipped_batches=3,
            proposal_lookup_batches=1, proposal_skipped_rows=3, proposal_lookup_rows=1,
            no_draft_batches=0, last_emit_tracked_rows=0, latency_gate_max_allowed_gap_ms=97.,
            latency_gate_max_blocked_gap_ms=120., speculative_after_prefill_batches=0, ngram_lookup_calls=1,
            latency_budget_ms=97., latency_gate_checks=2, latency_verify_samples=1,
            latency_recheck_samples=0, q1_recheck_calls=0, estimated_verify_ms=50., estimated_recheck_ms=35.,
            decode_batch_histogram={1: 4})
        self.assertEqual(telemetry_errors(D43_LATENCY, stats, {'r': [1, 2, 3, 4]}), [])
        stats.update(prefill_gated_drafts=1, proposal_skipped_batches=2, latency_gate_max_allowed_gap_ms=98.)
        errors = telemetry_errors(D43_LATENCY, stats, {'r': [1, 2, 3, 4]})
        for invariant in ('d43_early_gates_skip_proposals', 'd43_no_invented_prefill_drafts',
                          'd43_latency_budget_respected_at_gate'):
            self.assertIn({'telemetry_invariant': invariant}, errors)


if __name__ == '__main__':
    unittest.main()
