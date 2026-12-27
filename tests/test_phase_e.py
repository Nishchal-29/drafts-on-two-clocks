"""CPU-only tests for the frozen adapter and practice validation contract."""
import copy
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import phase_e_tools as e
import submission


def request(rid='r', budget=1, arrival=0, **extra):
    return dict(request_id=rid, arrival_ms=arrival, prompt_ids=[17], output_tokens=budget, **extra)


class DummyEngine:
    def __init__(self, tokens=(0,)):
        self.tokens = tokens
        self.active = {}
        self.waiting = []
        self.saved_emit = None

    def step(self, arrivals, emit):
        self.saved_emit = emit
        for req in arrivals:
            for token in self.tokens:
                emit(req['request_id'], token)


def fixtures():
    inputs = {
        'burst': [request('b', 5), request('b2', 1, 20)],
        'pressure': [request(f's{i}', 5, steady=True) for i in range(4)]
                    + [request('p', 2, 15)],
    }
    canary = dict(gpu='Tesla T4', torch='2.12.0+cu126', transformers='5.15.1', revision='rev')
    report = dict(environment={**{k: canary[k] for k in ('gpu', 'torch', 'transformers')},
                               'target_revision': canary['revision']}, workloads={})
    oracle = {}
    for w, reqs in inputs.items():
        groups = {}
        for variant, scale in [('baseline', 1), ('ablation', .7), ('optimized', .5)]:
            trial = dict(peak_allocated_mib=3000, token_ids={}, scheduled_arrival_ms={}, commit_ms={})
            for r in reqs:
                rid = r['request_id']
                at = r['arrival_ms']
                if w == 'pressure' and not r.get('steady'):
                    at += 40 * scale
                trial['scheduled_arrival_ms'][rid] = at
                trial['token_ids'][rid] = [0] * r['output_tokens']
                trial['commit_ms'][rid] = [at + (i + 1) * 10 * scale for i in range(r['output_tokens'])]
            groups[variant] = {'trials': [copy.deepcopy(trial) for _ in range(3)]}
        report['workloads'][w] = groups
        oracle[w] = copy.deepcopy(groups['baseline']['trials'][0]['token_ids'])
    return report, inputs, canary, oracle


class TestFrozenAdapter(unittest.TestCase):
    def test_mapping_and_fixed_options(self):
        d, c = ModuleType('src.phase_d'), ModuleType('src.phase_b_and_c')
        d.make_phase_d = Mock(side_effect=lambda *_args, **_kw: object())
        c.make_simple = Mock(side_effect=lambda *_args: object())
        context = object()
        with patch.dict(sys.modules, {'src.phase_d': d, 'src.phase_b_and_c': c}):
            a = submission.make_engine(context, 'optimized')
            b = submission.make_engine(context, 'optimized')
            self.assertIsNot(a, b)
            d.make_phase_d.assert_called_with(
                context, 'phase-d43-cooldown', max_draft=4, min_batch_drafts=2,
                logit_margin=.125, guard_scope='verify', guard_fallback='q1-serial',
                graph_min_batch=None, min_draft_coverage=.35)
            submission.make_engine(context, 'ablation')
            c.make_simple.assert_called_once_with(context, 'phase-c-graph')
            with self.assertRaises(ValueError):
                submission.make_engine(context, 'baseline')
            with self.assertRaises(TypeError):
                submission.OPTIMIZED_OPTIONS['max_draft'] = 3


class TestContract(unittest.TestCase):
    def test_immediate_emission_and_eos(self):
        raw = DummyEngine((0, 2))
        engine = e.CheckedEngine(raw)
        seen = []
        engine.step([request(budget=2)], lambda rid, tok: seen.append((rid, tok)))
        self.assertEqual(seen, [('r', 0), ('r', 2)])
        engine.check_complete()
        with self.assertRaisesRegex(e.ValidationError, 'outside synchronous'):
            raw.saved_emit('r', 1)

    def test_eight_commits_allowed(self):
        engine = e.CheckedEngine(DummyEngine(range(8)))
        engine.step([request(budget=8)], lambda *_: None)
        engine.check_complete()

    def test_contract_rejections(self):
        for tokens, budget, message in [
            (range(9), 9, 'eight commits'), ([True], 1, 'Python int'),
            ([0, 1], 1, 'budget exceeded'), ([-1], 1, 'Python int'),
        ]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(e.ValidationError, message):
                    e.CheckedEngine(DummyEngine(tokens)).step([request(budget=budget)], lambda *_: None)
        with self.assertRaisesRegex(e.ValidationError, 'Unexpected request fields'):
            e.CheckedEngine(DummyEngine()).step([request(steady=True)], lambda *_: None)
        engine = e.CheckedEngine(DummyEngine())
        engine.step([request()], lambda *_: None)
        with self.assertRaisesRegex(e.ValidationError, 'duplicate release'):
            engine.step([request()], lambda *_: None)

    def test_unreleased_and_incomplete(self):
        raw = DummyEngine()
        raw.step = lambda _, emit: emit('unknown', 0)
        with self.assertRaisesRegex(e.ValidationError, 'unreleased'):
            e.CheckedEngine(raw).step([], lambda *_: None)
        engine = e.CheckedEngine(DummyEngine())
        engine.step([request(budget=2)], lambda *_: None)
        with self.assertRaisesRegex(e.ValidationError, 'Incomplete'):
            engine.check_complete()

    def test_logical_state_freshness(self):
        raw = DummyEngine()
        raw.cache = SimpleNamespace(owned_slots=set(), seq_lens=[0], in_forward=False,
                                    free_slots={0}, max_active=1)
        raw.prefix_cache = SimpleNamespace(num_blocks=0, children={})
        raw.proposer = SimpleNamespace(local={}, corpus={})
        e.check_fresh_engine(raw)
        raw.cache.seq_lens[0] = 1
        with self.assertRaisesRegex(e.ValidationError, 'Logical KV'):
            e.check_fresh_engine(raw)
        raw.cache.seq_lens[0] = 0
        raw.prefix_cache.num_blocks = 1
        with self.assertRaisesRegex(e.ValidationError, 'Prefix cache'):
            e.check_fresh_engine(raw)
        raw.prefix_cache.num_blocks = 0
        raw.proposer.local['old'] = {}
        with self.assertRaisesRegex(e.ValidationError, 'N-gram state'):
            e.check_fresh_engine(raw)

    def test_tracked_factory(self):
        factory = e.TrackedFactory(lambda _: DummyEngine())
        warm = factory(None)
        warm.step([request()], lambda *_: None)
        timed = factory(None)
        self.assertIsNot(warm.engine, timed.engine)
        timed.step([request()], lambda *_: None)
        self.assertIs(factory.finish(), timed.engine)
        singleton = DummyEngine()
        bad = e.TrackedFactory(lambda _: singleton)
        bad(None).step([request()], lambda *_: None)
        with self.assertRaisesRegex(e.ValidationError, 'old engine'):
            bad(None)


class TestPracticeValidation(unittest.TestCase):
    def test_exact_schema_and_medians(self):
        report, inputs, canary, oracle = fixtures()
        rows = e.validate_practice(report, inputs, canary, oracle)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row['exact_request_fraction'] == 1 and row['latency_eligible'] for row in rows))
        for row in rows:
            if row['variant'] == 'optimized':
                self.assertEqual(row['primary_speedup_vs_baseline'], 2)

    def test_mismatch_with_independent_oracle(self):
        report, inputs, canary, oracle = fixtures()
        oracle['burst']['b'][0] = 7
        with self.assertRaisesRegex(e.ValidationError, 'independent oracle.*mismatch at token 0'):
            e.validate_practice(report, inputs, canary, oracle)

    def test_baseline_only_and_failed_trial(self):
        report, inputs, canary, _ = fixtures()
        e.validate_practice(report, inputs, canary)
        report['workloads']['burst']['optimized']['trials'][2]['token_ids']['b'][2] = 3
        with self.assertRaisesRegex(e.ValidationError, 'trial 3.*mismatch at token 2'):
            e.validate_practice(report, inputs, canary)

    def test_invalid_schema_and_timing(self):
        for mutation, message in [
            (lambda r: r['workloads']['burst']['ablation']['trials'].pop(), 'three trials'),
            (lambda r: r['environment'].update(torch='wrong'), 'Environment'),
            (lambda r: r['workloads']['pressure']['optimized']['trials'][0]['scheduled_arrival_ms'].update(p=0), 'scheduled release mismatch'),
            (lambda r: r['workloads']['burst']['baseline']['trials'][0]['commit_ms']['b'].reverse(), 'nonmonotonic'),
            (lambda r: r['workloads']['burst']['baseline']['trials'][0]['token_ids'].update(extra=[]), 'request ID'),
        ]:
            report, inputs, canary, oracle = fixtures()
            mutation(report)
            with self.subTest(message=message), self.assertRaisesRegex(e.ValidationError, message):
                e.validate_practice(report, inputs, canary, oracle)

    def test_latency_eligibility_distinct_from_exactness(self):
        report, inputs, canary, oracle = fixtures()
        for trial in report['workloads']['burst']['optimized']['trials']:
            trial['commit_ms']['b'][-1] = 500
        rows = e.validate_practice(report, inputs, canary, oracle)
        row = next(r for r in rows if r['workload'] == 'burst' and r['variant'] == 'optimized')
        self.assertEqual(row['exact_request_fraction'], 1)
        self.assertFalse(row['latency_eligible'])
        self.assertEqual(row['public_trace_latency_points_proxy'], 0)

    def test_sidecar_fingerprints(self):
        report, inputs, canary, oracle = fixtures()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(out=root/'practice.json', inputs=root/'inputs.json',
                                   canary=root/'canary.json', diagnostics=root/'diagnostics.json')
            for path, data in [(args.out, report), (args.inputs, inputs), (args.canary, canary)]:
                e.write_json(path, data)
            diag = dict(environment=report['environment'], practice_sha256=e.sha256(args.out),
                        settings=dict(input_sha256=e.sha256(args.inputs), canary_sha256=e.sha256(args.canary)),
                        validation=dict(status='passed', exact_replays=18, total_replays=18),
                        pinned_canary={k: True for k in ('independent_oracle_exact', *e.VARIANTS)},
                        oracle_token_ids=oracle)
            e.write_json(args.diagnostics, diag)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                e.validate(args)
            self.assertIn('saved independent oracle', output.getvalue())
            diag['practice_sha256'] = 'stale'
            e.write_json(args.diagnostics, diag)
            with self.assertRaisesRegex(e.ValidationError, 'Diagnostics do not match'):
                e.validate(args)


if __name__ == '__main__':
    unittest.main()
