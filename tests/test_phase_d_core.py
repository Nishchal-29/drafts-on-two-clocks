"""Dependency-free tests for greedy acceptance and the CPU n-gram index."""
import unittest
from dataclasses import dataclass, field

from src.speculative.ngram import InReplayNGram
from src.speculative.verification import draft_budget, greedy_commit, needs_serial_check
from phase_d_tools import CommitGuard, telemetry_errors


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


if __name__ == '__main__':
    unittest.main()
