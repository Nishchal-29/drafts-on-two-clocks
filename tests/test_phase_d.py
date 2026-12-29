"""CPU tensor/orchestration tests and optional pinned-T4 Qwen verification gates."""
import unittest
from types import SimpleNamespace

import torch

from src.phase_b_and_c import SimpleLeanExecutor
from src.phase_d import PhaseDEngine
from src.static_executor import StaticModelExecutor
from src.static_request import StaticRequestState
from src.speculative.verification import greedy_commit
from tests.test_phase_b import FakeExecutor, req


class FakeTarget(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(layer_types=['full_attention'], num_hidden_layers=1,
                                      num_key_value_heads=1, num_attention_heads=1,
                                      hidden_size=2, head_dim=2, vocab_size=64)

    def forward(self, input_ids, past_key_values=None, **kwargs):
        # Deterministic serial reference: next ID is always input ID + 1.
        kv = input_ids[:, None, :, None].expand(-1, 1, -1, 2).float()
        if past_key_values is not None:
            kv = torch.cat((past_key_values.layers[0].keys, kv), dim=2)
        cache = SimpleNamespace(layers=[SimpleNamespace(keys=kv, values=kv)],
                                get_seq_length=lambda: kv.shape[2])
        logits = torch.full((*input_ids.shape, self.config.vocab_size), -100.0)
        logits.scatter_(2, ((input_ids + 1) % self.config.vocab_size).unsqueeze(-1), 1.0)
        return SimpleNamespace(logits=logits, past_key_values=cache)


class SyntheticExecutor(StaticModelExecutor):
    """Uses the real static cache and verifier, but synthetic next-token logits."""
    def __init__(self):
        super().__init__(SimpleNamespace(target=FakeTarget(), device='cpu', max_active=8))
        self.input_rows = None
        self.mask = None

    def _forward(self, input_ids, slots):
        self.input_rows = input_ids.tolist()
        b, q = input_ids.shape
        self.cache.begin_forward(slots, q)
        self.mask = self.cache.build_attention_mask().clone()
        # Encode the input IDs into KV so stale/replaced positions are testable.
        kv = input_ids[:, None, :, None].expand(b, 1, q, 2).float()
        self.cache.update(kv, kv, 0)
        self.cache.end_forward()
        logits = torch.full((b, q, self.config.vocab_size), -100.0)
        logits.scatter_(2, ((input_ids + 1) % self.config.vocab_size).unsqueeze(-1), 1.0)
        return logits


def record(r, group):
    """Direct executor tests use the same committed-history invariant as the engine."""
    r.output_ids.extend(group)
    r.emitted_count += len(group)


def state(executor, rid, prompt_len, output_budget=16, first=10, emitted=1):
    slot = executor.cache.allocate()
    r = StaticRequestState(rid, 0, [1] * prompt_len, output_budget,
                           kv_slot_id=slot, prefill_offset=prompt_len,
                           emitted_count=emitted, last_token=torch.tensor([[first]]),
                           output_ids=[first] * emitted)
    executor.cache.seq_lens[slot] = prompt_len + emitted - 1
    return r


class TestVerifierCPU(unittest.TestCase):
    def test_early_emission_releases_confident_slot_before_q1_and_serial(self):
        e = SyntheticExecutor()
        e.logit_margin, e.guard_scope, e.guard_fallback = 0.25, 'verify', 'q1-serial'
        a = state(e, 'a', 3, first=2)
        b = state(e, 'b', 4, output_budget=4, first=10)
        c = state(e, 'c', 5, first=20)
        b_slot = b.kv_slot_id
        original, serial = e._forward, e._run_serial_recheck
        events = []

        def forward(ids, slots):
            logits = original(ids, slots)
            if ids.shape[1] > 1:
                logits[0, 0, 42] = 1.125
                logits[2, 0, 21] = 1.0
                logits[2, 0, 44] = 0.875
            else:
                self.assertNotIn(b_slot, e.cache.owned_slots)
                self.assertEqual(events, ['emit-b'])
                events.append('q1')
                logits[0, 0, 43] = 1.125
            return logits

        def check_serial(*args, **kwargs):
            self.assertEqual(events, ['emit-b', 'q1', 'emit-c'])
            events.append('serial')
            return serial(*args, **kwargs)

        def commit(r, group):
            events.append('emit-' + r.request_id)
            self.assertEqual(e.cache.get_seq_length(r.kv_slot_id),
                             len(r.prompt_ids) + r.emitted_count + len(group) - 1)
            record(r, group)
            if r.is_finished:
                e.cache.release(r.kv_slot_id)
                r.kv_slot_id = -1
                r.last_token = None

        e._forward, e._run_serial_recheck = forward, check_serial
        groups = e.verify_batch([a, b, c], [[42, 43], [11, 12], []], on_group=commit)
        self.assertEqual(groups, [[3], [11, 12, 13], [21]])
        self.assertEqual(events, ['emit-b', 'q1', 'emit-c', 'serial', 'emit-a'])
        self.assertEqual(e.early_emit_groups, 1)
        self.assertEqual(e.early_emit_tokens, 3)
        self.assertEqual(e.q1_recheck_escalated_rows, 1)
        self.assertEqual(e.verify_accepted_tokens, 2)

    def test_verify_only_scope_skips_prefill_and_q1(self):
        e = SyntheticExecutor()
        e.logit_margin = float('inf')
        e.guard_scope = 'verify'
        r = StaticRequestState('a', 0, [1, 1, 1], 8, kv_slot_id=e.cache.allocate())
        record(r, [e.prefill_chunk(r)])
        record(r, e.decode_batch([r]))
        self.assertEqual(r.output_ids, [2, 3])
        self.assertEqual(e.serial_target_calls, 0)
        self.assertEqual(sum(e.guard_checked_rows.values()), 0)

    def test_q1_recheck_batches_risky_rows_and_discards_later_tokens(self):
        e = SyntheticExecutor()
        e.logit_margin, e.guard_scope, e.guard_fallback = 0.25, 'verify', 'q1-serial'
        a = state(e, 'a', 3, first=2)
        b = state(e, 'b', 4, first=10)
        c = state(e, 'c', 5, first=20)
        original = e._forward
        calls = []

        def ambiguous(input_ids, slots):
            calls.append((list(slots), input_ids.shape[1]))
            logits = original(input_ids, slots)
            if input_ids.shape[1] > 1:
                logits[0, 1, 42] = 1.125  # later risk: discard even accepted prefix
                logits[2, 0, 42] = 1.125  # K=0 row still has Q>1 risk
            return logits

        e._forward = ambiguous
        groups = e.verify_batch([a, b, c], [[3, 4], [11, 12], []])
        self.assertEqual(groups, [[3], [11, 12, 13], [21]])
        self.assertEqual(calls, [([a.kv_slot_id, b.kv_slot_id, c.kv_slot_id], 3),
                                 ([a.kv_slot_id, c.kv_slot_id], 1)])
        self.assertEqual([e.cache.get_seq_length(r.kv_slot_id) for r in (a, b, c)], [4, 7, 6])
        self.assertEqual(e.q1_recheck_calls, 1)
        self.assertEqual(e.q1_recheck_resolved_rows, 2)
        self.assertEqual(e.serial_target_calls, 0)
        self.assertEqual(e.verify_accepted_tokens, 2)
        self.assertEqual(e.get_stats()['total_target_forwards'], 2)
        self.assertFalse(a.speculative_kv)
        self.assertTrue(b.speculative_kv)
        self.assertFalse(c.speculative_kv)
        for r, group in zip((a, b, c), groups):
            record(r, group)
        self.assertEqual(e.decode_batch([a, b, c]), [4, 14, 22])

    def test_q1_low_confidence_disagreement_escalates_one_token(self):
        e = SyntheticExecutor()
        e.logit_margin, e.guard_scope, e.guard_fallback = 0.25, 'verify', 'q1-serial'
        r = state(e, 'a', 3, first=2)
        original = e._forward

        def ambiguous(input_ids, slots):
            logits = original(input_ids, slots)
            logits[0, 0, 42 if input_ids.shape[1] > 1 else 43] = 1.125
            return logits

        e._forward = ambiguous
        self.assertEqual(e.verify_batch([r], [[42, 43, 44]]), [[3]])
        self.assertEqual(e.q1_recheck_escalated_rows, 1)
        self.assertEqual(e.serial_target_calls, 2)  # prompt + one decode; no extra draft accepted
        self.assertEqual(e.serial_changed_groups, 1)
        self.assertEqual(e.cache.get_seq_length(r.kv_slot_id), 4)
        self.assertEqual(r.last_token.item(), 3)
        self.assertFalse(r.speculative_kv)

    def test_verify_history_only_checks_retained_q_gt_1_kv(self):
        e = SyntheticExecutor()
        e.logit_margin, e.guard_scope = 0.25, 'verify-history'
        a = state(e, 'a', 3, first=2)
        b = state(e, 'b', 3, first=2)
        c = state(e, 'c', 3, first=2)
        groups = e.verify_batch([a, b], [[3, 4], []])
        for r, group in zip((a, b), groups):
            record(r, group)
        self.assertTrue(a.speculative_kv)
        self.assertTrue(b.speculative_kv)  # K=0 padding is still Q>1 KV
        self.assertFalse(c.speculative_kv)
        e.decode_batch([a, b, c])
        self.assertEqual(e.guard_checked_rows['eager-q1'], 2)

    def test_serial_guard_rejects_false_fast_accept_and_rolls_back(self):
        e = SyntheticExecutor()
        r = state(e, 'a', 3, first=2)
        e.logit_margin = 0.25
        original = e._forward

        def ambiguous(input_ids, slots):
            logits = original(input_ids, slots)
            logits[0, 0, 42] = 1.125
            return logits

        e._forward = ambiguous
        # Fast path appears to accept all three; serial verification rejects
        # the very first proposal. Neither that draft nor its suffix survives.
        self.assertEqual(e.verify_batch([r], [[42, 43, 44]]), [[3]])
        self.assertEqual(e.cache.get_seq_length(r.kv_slot_id), 4)
        self.assertEqual(r.last_token.item(), 3)
        self.assertEqual(e.verify_accepted_tokens, 0)
        self.assertEqual(e.verify_rolled_back_positions, 3)
        self.assertEqual(e.serial_changed_groups, 1)
        record(r, [3])
        e._forward = original
        self.assertEqual(e.decode_batch([r]), [4])
        self.assertEqual(e.cache.k_cache[0, r.kv_slot_id, 0, 4, 0].item(), 3)

    def test_serial_recheck_corrects_wrong_fast_prediction_and_catches_up(self):
        e = SyntheticExecutor()
        r = state(e, 'a', 3, first=2)
        e.logit_margin = 0.25
        original = e._forward

        def ambiguous(input_ids, slots):
            logits = original(input_ids, slots)
            # Wrong fast argmax at the first decision; serial target prefers 3.
            logits[0, 0, 42] = 1.125
            return logits

        e._forward = ambiguous
        # Rechecking must allow the genuinely valid draft and bonus even
        # though the batched FP16 fast path rejected the first draft.
        group = e.verify_batch([r], [[3, 4]])[0]
        self.assertEqual(group, [3, 4, 5])
        self.assertEqual(r.last_token.item(), 5)
        self.assertEqual(e.cache.get_seq_length(r.kv_slot_id), 6)
        self.assertEqual(e.cache.k_cache[0, r.kv_slot_id, 0, :6, 0].tolist(), [1, 1, 1, 2, 3, 4])
        self.assertEqual(e.serial_changed_groups, 1)
        self.assertEqual(e.verify_accepted_tokens, 2)
        record(r, group)
        e._forward = original
        record(r, e.decode_batch([r]))  # confident fast Q=1, no serial replay
        self.assertEqual(e.serial_recheck_rows, 1)
        e._forward = ambiguous
        group = e.verify_batch([r], [[7, 42]])[0]
        self.assertEqual(group, [7, 8])
        self.assertEqual(e.serial_catchup_calls, 1)
        self.assertEqual(e.serial_changed_groups, 2)
        self.assertEqual(e.cache.get_seq_length(r.kv_slot_id), 9)
        self.assertEqual(r.reference_count, r.emitted_count + len(group))

    def test_padded_mixed_noncontiguous_batch_and_rollback(self):
        e = SyntheticExecutor()
        a = state(e, 'a', 3)
        spare = state(e, 'spare', 4)
        b = state(e, 'b', 7)
        c = state(e, 'c', 2, output_budget=2)
        e.cache.release(spare.kv_slot_id)
        slots = [r.kv_slot_id for r in (b, a, c)]  # non-contiguous, reverse order
        before = [e.cache.get_seq_length(s) for s in slots]
        groups = e.verify_batch([b, a, c], [[11, 12, 35, 14], [11, 12], [11]])
        self.assertEqual(groups, [[11, 12, 13], [11, 12, 13], [11]])
        self.assertEqual(e.input_rows, [[10, 11, 12, 35, 14], [10, 11, 12, 0, 0], [10, 0, 0, 0, 0]])
        self.assertEqual(e.mask.shape, (3, 1, 5, 12))
        for i, (r, group, old) in enumerate(zip((b, a, c), groups, before)):
            self.assertEqual(e.cache.get_seq_length(r.kv_slot_id), old + len(group))
            self.assertEqual(r.last_token.item(), group[-1])
            # Every query sees only positions at or before itself.
            for j in range(5):
                self.assertEqual(e.mask[i, 0, j].sum().item(), old + j + 1)
            record(r, group)

        self.assertEqual(e.get_stats()['verify_padding_tokens'], 6)
        self.assertEqual(e.get_stats()['verify_rolled_back_positions'], 8)
        # Rejected B draft 35 is still physically present at the old next KV
        # position, but the logical rollback hides it. The next decode overwrites it.
        self.assertEqual(e.cache.k_cache[0, b.kv_slot_id, 0, before[0] + 3, 0].item(), 35)
        self.assertEqual(e.verify_batch([b], [[]]), [[14]])
        self.assertEqual(e.cache.k_cache[0, b.kv_slot_id, 0, before[0] + 3, 0].item(), 13)
        self.assertEqual(e.verify_calls, 1)

    def test_budget_caps_eight_and_cache_headroom(self):
        e = SyntheticExecutor()
        a = state(e, 'a', 768, output_budget=64, first=10, emitted=56)
        b = state(e, 'b', 768, output_budget=64, first=20, emitted=63)
        groups = e.verify_batch([a, b], [list(range(11, 30)), [21, 22]])
        self.assertEqual(groups[0], list(range(11, 19)))
        self.assertEqual(groups[1], [21])
        self.assertEqual(e.cache.get_seq_length(a.kv_slot_id), 831)
        self.assertEqual(e.cache.get_seq_length(b.kv_slot_id), 831)
        self.assertEqual(e.input_rows[1], [20, 0, 0, 0, 0, 0, 0, 0])
        e.cache.release(a.kv_slot_id)
        self.assertEqual(e.cache.allocate(), a.kv_slot_id)
        self.assertEqual(e.cache.get_seq_length(a.kv_slot_id), 0)

    def test_zero_draft_virtual_dispatch(self):
        e = SyntheticExecutor()
        r = state(e, 'a', 2)
        seen = []
        e.decode_batch = lambda requests: seen.append(requests) or [11]
        self.assertEqual(e.verify_batch([r], [[]]), [[11]])
        self.assertEqual(seen, [[r]])
        self.assertEqual(e.verify_calls, 0)


class FakeSpecExecutor(FakeExecutor):
    def verify_batch(self, rs, proposals, *, on_group=None):
        self.calls.append(('verify', tuple(tuple(p) for p in proposals)))
        groups = []
        for r, draft in zip(rs, proposals, strict=True):
            group = [*draft, 0]  # synthetic correction; EOS-like ID is ordinary
            self.cache.lengths[r.kv_slot_id] += len(group)
            groups.append(group)
            if on_group is not None:
                on_group(r, group)
        return groups


def fake_engine(n=2, **options):
    return PhaseDEngine(SimpleNamespace(max_active=n), _executor=FakeSpecExecutor(n),
                        prefix_cache=False, **options)


class TestPhaseDScheduler(unittest.TestCase):
    def test_d43_cooldown_skips_lookups_in_prefill_and_one_transition_step(self):
        e = fake_engine(2, early_emit=True, prefill_aware=True, min_draft_coverage=0.35,
                        defer_readmitted_recheck_prefill=True, trace_steps=True, temporal_mode='cooldown')
        calls = []
        e.proposer.propose = lambda r: calls.append(r.request_id) or [42, 43]
        emit = lambda *args: None
        e.step([req('a', 1, 16)], emit)
        e.step([req('b', 300, 16)], emit)  # active prefill, first 256 tokens
        e.step([], emit)  # active prefill, final 44 tokens
        self.assertTrue(e.active['b'].prefill_done)
        self.assertEqual(calls, [])
        e.step([], emit)  # one decode-only cooldown round
        self.assertEqual(calls, [])
        self.assertEqual(e.gate_reason_counts, {'active_prefill': 2, 'prefill_cooldown': 1})
        self.assertEqual(e.prefill_gated_drafts, 0)
        self.assertEqual(e.no_draft_batches, 0)
        self.assertEqual(e.proposal_skipped_batches, 3)
        self.assertEqual(e.proposal_skipped_rows, 4)
        e.step([], emit)
        self.assertEqual(calls, ['a', 'b'])
        self.assertEqual(e.speculative_batches, 1)
        self.assertEqual(e.proposal_lookup_batches, 1)
        self.assertEqual(e.proposed_before_gate, 4)
        self.assertEqual(e.prefill_deferred_steps, 0)

    def test_d43_latency_gate_uses_actual_early_emission_age_and_stage_a_cost(self):
        now = [1.0]
        e = fake_engine(2, early_emit=True, prefill_aware=True, min_draft_coverage=0.35,
                        defer_readmitted_recheck_prefill=True, trace_steps=True,
                        temporal_mode='latency-aware', _clock=lambda: now[0])
        lookups, emitted = [], []
        e.proposer.propose = lambda r: lookups.append(r.request_id) or [42, 43]
        def emit(rid, tok):
            emitted.append((rid, tok, now[0] * 1000.0, e.last_emit_ms.get(rid)))
        e.step([req('a', 1, 16), req('b', 1, 16)], emit)
        self.assertEqual(e.last_emit_ms, {})  # no decode yet
        e.step([], emit)  # a decodes while b finishes prefill
        self.assertIn('a', e.last_emit_ms)
        self.assertNotIn('b', e.last_emit_ms)
        e.step([], emit)  # both decode during transition cooldown
        self.assertEqual(lookups, [])
        self.assertEqual(e.last_emit_ms, {'a': 1000.0, 'b': 1000.0})
        self.assertEqual(e.latency_estimate.predicted_gap(0), 85.)

        # Simulate early emission, then a real Stage A pass for another row.
        e.executor.eager_verify_wall_ms = 0.
        e.executor.q1_recheck_wall_ms = 0.
        e.executor.q1_recheck_calls = 0
        def verify(rs, proposals, *, on_group):
            now[0] += 0.050
            e.executor.eager_verify_wall_ms += 50.
            a, b = rs
            e.cache.lengths[a.kv_slot_id] += 3
            on_group(a, [42, 43, 0])
            now[0] += 0.035
            e.executor.q1_recheck_wall_ms += 35.
            e.executor.q1_recheck_calls += 1
            e.cache.lengths[b.kv_slot_id] += 1
            on_group(b, [0])
        e.executor.verify_batch = verify
        e.step([], emit)
        self.assertEqual(lookups, ['a', 'b'])
        self.assertEqual(e.speculative_batches, 1)
        self.assertAlmostEqual(e.last_emit_ms['b'] - e.last_emit_ms['a'], 35.)
        self.assertEqual(e.latency_estimate.recheck_samples, 1)
        for rid, tok, callback_ms, tracked_ms in emitted[-4:]:
            self.assertEqual(callback_ms, tracked_ms)

        e.step([], emit)  # a's early emission is now too old for 85ms reserve
        self.assertEqual(e.gate_reason_counts['latency_budget'], 1)
        self.assertEqual(lookups, ['a', 'b'])
        self.assertEqual(e.latency_gate_checks, 2)
        self.assertEqual(e.latency_estimate.verify_samples, 1)
        self.assertEqual(e.last_emit_ms['a'], e.last_emit_ms['b'])

        # Finished rows must be removed, and new engines inherit no samples.
        e.proposer.propose = lambda r: []
        while e.has_work:
            e.step([], emit)
        self.assertEqual(e.last_emit_ms, {})
        fresh = fake_engine(1, temporal_mode='latency-aware')
        self.assertEqual(fresh.last_emit_ms, {})
        self.assertEqual(fresh.latency_estimate.verify_samples, 0)

    def test_d43_cooldown_does_not_gate_on_waiting_queue(self):
        e = fake_engine(1, early_emit=True, prefill_aware=True, min_draft_coverage=0.35,
                        temporal_mode='cooldown', defer_readmitted_recheck_prefill=True)
        e.proposer.propose = lambda r: [42, 43]
        emit = lambda *args: None
        e.step([req('a', 1, 5), req('b', 600, 1)], emit)
        e.step([], emit)  # initial cooldown
        self.assertEqual(e.gate_reason_counts['prefill_cooldown'], 1)
        self.assertEqual(len(e.waiting), 1)
        e.step([], emit)  # speculates and finishes a despite waiting b
        self.assertEqual(e.speculative_while_waiting_batches, 1)
        self.assertEqual(e.readmissions, 1)
        self.assertEqual(e.active['b'].prefill_offset, 512)

    def test_d4_active_prefill_blocks_verification_until_prefill_finishes(self):
        e = fake_engine(2, early_emit=True, prefill_aware=True, min_draft_coverage=0.35,
                        defer_readmitted_recheck_prefill=True, trace_steps=True)
        emit = lambda *args: None
        e.step([req('a', 1, 16)], emit)
        e.proposer.propose = lambda r: [42, 43]
        # b arrives with a free slot: it is admitted before the decode decision.
        e.step([req('b', 300, 16)], emit)
        self.assertEqual(e.active['b'].prefill_offset, 256)
        self.assertEqual(e.gate_reason_counts['active_prefill'], 1)
        self.assertEqual(e.speculative_batches, 0)
        e.step([], emit)
        self.assertTrue(e.active['b'].prefill_done)
        self.assertEqual(e.gate_reason_counts['active_prefill'], 2)
        self.assertEqual(e.prefill_gated_drafts, 4)
        e.step([], emit)
        self.assertEqual(e.speculative_batches, 1)
        self.assertEqual(e.speculative_with_active_prefill_batches, 0)
        self.assertIsNotNone(e.get_stats()['worst_step_trace'])

    def test_d4_waiting_queue_alone_does_not_block_speculation(self):
        e = fake_engine(1, early_emit=True, prefill_aware=True, min_draft_coverage=0.35,
                        defer_readmitted_recheck_prefill=True)
        out = []
        emit = lambda r, t: out.append((r, t))
        e.step([req('a', 1, 4), req('b', 600, 1)], emit)
        self.assertEqual(len(e.waiting), 1)
        e.proposer.propose = lambda r: [42, 43]
        e.step([], emit)
        self.assertEqual(e.speculative_while_waiting_batches, 1)
        self.assertEqual(e.readmissions, 1)
        # No numerical recheck: readmit and immediately prefill as before.
        self.assertEqual(e.active['b'].prefill_offset, 512)
        self.assertEqual(e.prefill_deferred_steps, 0)
        self.assertEqual(out, [('a', 0), ('a', 42), ('a', 43), ('a', 0)])

    def test_d4_rechecked_readmission_skips_only_new_first_prefill(self):
        for counter in ('q1_recheck_calls', 'serial_target_calls'):
            with self.subTest(counter=counter):
                e = fake_engine(2, early_emit=True, prefill_aware=True, min_draft_coverage=0.35,
                                defer_readmitted_recheck_prefill=True, trace_steps=True)
                out = []
                emit = lambda r, t: out.append((r, t))
                e.step([req('a', 1, 5), req('b', 1, 16), req('c', 600, 1)], emit)
                e.proposer.propose = lambda r: [42, 43]
                e.step([], emit)  # active prefill blocks speculation; b prefills.
                setattr(e.executor, counter, 0)

                def verify(rs, proposals, *, on_group=None):
                    setattr(e.executor, counter, getattr(e.executor, counter) + 1)
                    groups = []
                    for r, draft in zip(rs, proposals):
                        # a confidently completes, b is ambiguous and makes a
                        # one-token Stage A/B commit. No extra output is hidden.
                        group = [*draft, 0] if r.request_id == 'a' else [0]
                        e.cache.lengths[r.kv_slot_id] += len(group)
                        groups.append(group)
                        on_group(r, group)
                    return groups

                e.executor.verify_batch = verify
                e.step([], emit)
                self.assertEqual(e.active['c'].prefill_offset, 0)
                self.assertEqual(e.readmit_recheck_deferred_steps, 1)
                self.assertEqual(e.prefill_deferred_steps, 1)
                self.assertEqual(e.recheck_prefill_same_step, 0)
                e.step([], emit)  # c is active now, gating speculation.
                self.assertEqual(e.active['c'].prefill_offset, 256)
                self.assertEqual(e.prefill_deferred_steps, 1)
                self.assertEqual(e.prefill_forced_after_defer, 0)
                self.assertEqual(e.speculative_batches, 1)

    def test_d4_cleanup_recheck_does_not_defer_existing_prefill(self):
        e = fake_engine(2, early_emit=True, defer_readmitted_recheck_prefill=True)
        emit = lambda *args: None
        e.step([req('a', 1, 16), req('b', 600, 1)], emit)
        e.proposer.propose = lambda r: [42, 43]
        original = e.executor.verify_batch
        e.executor.q1_recheck_calls = 0
        def recheck(rs, proposals, **kwargs):
            e.executor.q1_recheck_calls += 1
            return original(rs, proposals, **kwargs)
        e.executor.verify_batch = recheck
        e.step([], emit)
        self.assertEqual(e.active['b'].prefill_offset, 256)
        self.assertEqual(e.prefill_deferred_steps, 0)
        self.assertEqual(e.recheck_prefill_same_step, 1)

    def test_d4_coverage_gate_is_normalized_by_decoding_batch(self):
        e = fake_engine(4, early_emit=True, prefill_aware=True, min_draft_coverage=0.35)
        emit = lambda *args: None
        e.proposer.propose = lambda r: []
        e.step([req(str(i), 1, 16) for i in range(4)], emit)
        for _ in range(3):
            e.step([], emit)
        e.proposer.propose = lambda r: [42, 43] if r.request_id == '0' else []
        e.step([], emit)
        self.assertEqual(e.gate_reason_counts['low_coverage'], 1)
        self.assertEqual(e.coverage_gated_drafts, 2)
        e.proposer.propose = lambda r: [42, 43] if r.request_id in ('0', '1') else []
        e.step([], emit)
        self.assertEqual(e.speculative_batches, 1)

    def test_recheck_defers_only_one_prefill_and_callback_commits_once(self):
        e = fake_engine(2, early_emit=True, defer_recheck_prefill=True)
        out = []
        emit = lambda r, t: out.append((r, t))
        e.step([req('a', 1, 16), req('b', 600, 1)], emit)
        e.proposer.propose = lambda r: [42, 43]
        original = e.executor.verify_batch
        e.executor.q1_recheck_calls = 0

        def recheck(rs, proposals, **kwargs):
            e.executor.q1_recheck_calls += 1
            return original(rs, proposals, **kwargs)

        e.executor.verify_batch = recheck
        e.step([], emit)
        self.assertEqual(e.active['b'].prefill_offset, 0)
        self.assertEqual(e.prefill_deferred_steps, 1)
        self.assertEqual(e.active['a'].emitted_count, 4)
        e.step([], emit)
        self.assertEqual(e.active['b'].prefill_offset, 256)
        self.assertEqual(e.prefill_forced_after_defer, 1)
        e.proposer.propose = lambda r: []
        e.step([], emit)
        self.assertEqual(e.active['b'].prefill_offset, 512)
        self.assertEqual(e.prefill_deferred_steps, 1)

    def test_no_match_and_min_batch_gate_use_normal_decoder(self):
        e = fake_engine()
        out = []
        emit = lambda r, t: out.append((r, t))
        e.step([req('a', 1, 5)], emit)
        e.proposer.propose = lambda r: []
        e.step([], emit)
        e.proposer.propose = lambda r: [42]
        e.step([], emit)
        self.assertEqual(e.no_draft_batches, 1)
        self.assertEqual(e.below_min_batches, 1)
        self.assertEqual(e.gated_drafts, 1)
        self.assertEqual(e.q1_fallback_batches, 2)
        self.assertFalse(any(c[0] == 'verify' for c in e.executor.calls))

    def test_multi_commit_eos_readmit_and_corpus_lifecycle(self):
        e = fake_engine(1, mode='ngram')
        out = []
        emit = lambda r, t: out.append((r, t))
        a = dict(request_id='a', arrival_ms=0, prompt_ids=[1, 2, 3, 4], output_tokens=4)
        b = dict(request_id='b', arrival_ms=0, prompt_ids=[91, 92, 93], output_tokens=1)
        e.step([a, b], emit)
        # B is queued but has not been admitted/indexed.
        self.assertNotIn((91, 92), e.proposer.corpus)
        e.proposer.propose = lambda r: [8, 9]
        e.step([], emit)
        self.assertEqual(out, [('a', 0), ('a', 8), ('a', 9), ('a', 0), ('b', 0)])
        self.assertEqual(e.speculative_batches, 1)
        self.assertEqual(e.readmissions, 1)
        self.assertFalse(e.has_work)
        self.assertEqual(e.cache.lengths, {})
        self.assertEqual(e.proposer.local, {})
        self.assertIn((91, 92), e.proposer.corpus)
        self.assertEqual(e.proposer.observed_output_tokens, 5)
        fresh = fake_engine(1)
        self.assertEqual(len(fresh.proposer.corpus), 0)

    def test_two_small_matches_are_verified_as_one_batch(self):
        e = fake_engine(2)
        out = []
        emit = lambda r, t: out.append((r, t))
        e.step([req('a', 1, 6), req('b', 1, 6)], emit)
        e.proposer.propose = lambda r: []
        e.step([], emit)  # decode a, prefill b
        e.proposer.propose = lambda r: [42]
        e.step([], emit)
        self.assertEqual(e.speculative_batches, 1)
        self.assertIn(('verify', ((42,), (42,))), e.executor.calls)
        self.assertEqual(out[-4:], [('a', 42), ('a', 0), ('b', 42), ('b', 0)])

    def test_single_output_budget(self):
        e = fake_engine(1)
        out = []
        e.step([req('one', 1, 1)], lambda r, t: out.append((r, t)))
        self.assertEqual(out, [('one', 0)])
        self.assertFalse(e.has_work)
        self.assertEqual(e.speculative_batches, 0)


def on_t4():
    return torch.cuda.is_available() and torch.cuda.get_device_name(0).endswith('T4')


@unittest.skipUnless(on_t4(), 'Pinned Colab T4 required for FP16 oracle verification')
class TestQwenVerifierT4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.model import load_context
        from tests.oracle import oracle_generate
        cls.ctx = load_context()
        lengths = [1, 17, 33, 63, 128, 129, 257, 768]
        cls.prompts = [[17 + (j % (3 + i)) for j in range(n)] for i, n in enumerate(lengths)]
        cls.budgets = [2, 8, 8, 2, 8, 8, 8, 8]
        cls.refs = [oracle_generate(cls.ctx, p, b) for p, b in zip(cls.prompts, cls.budgets)]

    def _check_groups(self, e, requests, groups):
        for r, group in zip(requests, groups, strict=True):
            i = int(r.request_id)
            expected = self.refs[i][r.emitted_count:r.emitted_count + len(group)]
            self.assertEqual(group, expected, f'FP16 oracle mismatch for request {i} at {r.emitted_count}')
            record(r, group)
            self.assertEqual(e.cache.get_seq_length(r.kv_slot_id), len(r.prompt_ids) + r.emitted_count - 1)
            if r.is_finished:
                e.cache.release(r.kv_slot_id)

    def test_fixed_q5_graph_mixed_drafts_slot_holes_and_q1_fallback(self):
        from src.cuda_graph_decoder import clear_shared_graph_runtimes
        clear_shared_graph_runtimes(self.ctx.target)
        e = SimpleLeanExecutor(self.ctx, contiguous_fast_path=True, use_cuda_graph=True, graph_min_batch=1)
        e.logit_margin, e.guard_scope, e.guard_fallback = 0.125, 'verify', 'q1-serial'
        rs = []
        try:
            for i in (1, 3, 6, 7):
                r = StaticRequestState(str(i), 0, self.prompts[i], self.budgets[i], kv_slot_id=e.cache.allocate())
                while not r.prefill_done:
                    first = e.prefill_chunk(r, 128)
                self.assertEqual(first, self.refs[i][0])
                record(r, [first])
                rs.append(r)
            self.assertEqual(e.cache.max_seq_len, 848)
            self.assertIs(e.graph_verifier.cache, e.graph_decoder.cache)
            self.assertEqual(e.graph_verifier.dummy_start, 843)
            proposals = [self.refs[1][1:3], [], self.refs[6][1:2], self.refs[7][1:5]]
            # Includes a final one-token row (slot 1), four-token draft, and mixed
            # sequence lengths. Early callbacks release a finished row.
            callback_ids = []
            def commit(r, group):
                self._check_groups(e, [r], [group])
                callback_ids.append(r.request_id)
            e.verify_batch(rs, proposals, on_group=commit)
            self.assertCountEqual(callback_ids, [r.request_id for r in rs])
            self.assertEqual(e.graph_verify_calls, 1)
            self.assertEqual(e.verify_physical_q_histogram, {5: 1})
            self.assertEqual(e.graph_verify_inactive_tokens, 20)
            active = [r for r in rs if not r.is_finished]
            active.reverse()
            e.verify_batch(active, [[] for _ in active], on_group=commit)
            self.assertEqual(e.graph_decode_calls, 1)
            active = [r for r in active if not r.is_finished]
            # Force another Q=5 launch when logical Q=2, with noncontiguous slots.
            proposals = [self.refs[int(r.request_id)][r.emitted_count:r.emitted_count+1]
                         if r.remaining_output > 1 else [] for r in active]
            if any(proposals):
                e.verify_batch(active, proposals, on_group=commit)
                self.assertEqual(e.graph_verify_calls, 2)
                self.assertEqual(e.verify_physical_q_histogram, {5: 2})
                self.assertIn(2, e.verify_q_histogram)
            # Physical boundary probe: synthetic KV prefix of length 831,
            # representing the maximum legal prompt + committed history.
            # No oracle assertion here; check write positions and isolation.
            e.cache.reset(zero_buffers=True)
            slot = e.cache.allocate()
            for offset in range(0, 831, 128):
                count = min(128, 831 - offset)
                e._forward(torch.full((1, count), 17, dtype=torch.long, device=e.device), [slot])
            prefix = e.cache.k_cache[0, slot, :, :831, :].clone()
            # Below crossover uses eager at the actual logical Q.
            e.graph_min_batch = 8
            _, _, _, q = e._verify_forward([[17, 18]], [slot], guarded=True)
            self.assertEqual(q, 2)
            self.assertEqual(e.eager_verify_calls, 1)
            e.cache.rollback(slot, 831)
            e.graph_verifier.verify([[17, 18]], [slot])
            self.assertEqual(e.graph_verifier.static_pos_ids[slot].tolist(), list(range(831, 836)))
            self.assertEqual(e.graph_verifier.static_pos_ids[1].tolist(), list(range(843, 848)))
            self.assertEqual(e.cache.seq_lens, [836] + [0]*7)
            self.assertTrue(torch.equal(prefix, e.cache.k_cache[0, slot, :, :831, :]))
            e.cache.rollback(slot, 832)
            self.assertEqual(e.cache.get_seq_length(slot), 832)
        finally:
            del e
            clear_shared_graph_runtimes(self.ctx.target)

    def test_all_q_shapes_mixed_lengths_then_graph_and_noncontiguous(self):
        # Oracle-derived proposals are intentionally used ONLY in this unit
        # test, to exercise exact acceptance/rejection paths. Timed engines
        # never access them (phase-d-verify repeats a committed token instead).
        for k in (1, 2, 3, 4):
            with self.subTest(q=k+1):
                e = SimpleLeanExecutor(self.ctx, contiguous_fast_path=True, use_cuda_graph=True)
                e.logit_margin = 0.25
                rs = []
                proposals = []
                for i, (prompt, budget, ref) in enumerate(zip(self.prompts, self.budgets, self.refs)):
                    r = StaticRequestState(str(i), 0, prompt, budget, kv_slot_id=e.cache.allocate())
                    first = None
                    while not r.prefill_done:
                        first = e.prefill_chunk(r, 128)
                    self.assertEqual(first, ref[0])
                    record(r, [first])
                    rs.append(r)
                    length = 0 if i in (0, 3) else (min(1, k) if i == 2 else k)
                    draft = ref[1:1 + length].copy()
                    if i in (4, 5, 6) and draft:
                        j = {4: 0, 5: len(draft)//2, 6: len(draft)-1}[i]
                        draft[j] = (draft[j] + 1) % e.config.vocab_size
                    proposals.append(draft)
                groups = e.verify_batch(rs, proposals)
                self.assertEqual(e.verify_q_histogram, {k+1: 1})
                self.assertEqual(len(groups[1]), k+1)  # complete acceptance + bonus
                for i, (draft, group) in enumerate(zip(proposals, groups, strict=True)):
                    expected, _ = greedy_commit(draft, self.refs[i][1:1 + len(draft) + 1])
                    self.assertEqual(group, expected, f'Q={k+1}, row={i}, acceptance mismatch')
                self._check_groups(e, rs, groups)

                active = [r for r in rs if not r.is_finished]
                # Interior holes (slots 0 and 3) exercise the non-contiguous path.
                proposals = [self.refs[int(r.request_id)][r.emitted_count:r.emitted_count + 1]
                             if r.remaining_output > 1 else [] for r in active]
                self._check_groups(e, active, e.verify_batch(active, proposals))
                active = [r for r in active if not r.is_finished]
                if active:
                    self._check_groups(e, active, e.verify_batch(active, [[] for _ in active]))
                    self.assertEqual(e.graph_decode_calls, 1)
                for r in active:
                    if not r.is_finished:
                        e.cache.release(r.kv_slot_id)

    def test_forced_serial_guard_prefill_verify_and_graph(self):
        e = SimpleLeanExecutor(self.ctx, contiguous_fast_path=True, use_cuda_graph=True)
        e.logit_margin = float('inf')  # force guard in this test only
        i = 6
        r = StaticRequestState(str(i), 0, self.prompts[i], self.budgets[i], kv_slot_id=e.cache.allocate())
        while not r.prefill_done:
            first = e.prefill_chunk(r, 256)
        self.assertEqual(first, self.refs[i][0])
        record(r, [first])
        self.assertEqual(e.serial_prefill_calls, 3)  # 257-token prompt, reference chunks of 128
        self._check_groups(e, [r], e.verify_batch([r], [self.refs[i][1:3]]))
        self._check_groups(e, [r], [e.decode_batch([r])])
        self.assertEqual(e.graph_decode_calls, 1)
        self.assertEqual(e.serial_recheck_rows, 3)
        self.assertEqual(e.serial_target_calls, 7)  # three prefills, three verify steps, one graph recheck
        self.assertEqual(r.reference_count, r.emitted_count)
        e.cache.release(r.kv_slot_id)

    def test_two_stage_guard_uses_existing_graph_and_one_commit(self):
        e = SimpleLeanExecutor(self.ctx, contiguous_fast_path=True, use_cuda_graph=True)
        e.logit_margin, e.guard_scope, e.guard_fallback = float('inf'), 'verify', 'q1-serial'
        rs = []
        for i in (1, 6):
            r = StaticRequestState(str(i), 0, self.prompts[i], self.budgets[i], kv_slot_id=e.cache.allocate())
            while not r.prefill_done:
                first = e.prefill_chunk(r, 128)
            self.assertEqual(first, self.refs[i][0])
            record(r, [first])
            rs.append(r)
        groups = e.verify_batch(rs, [self.refs[1][1:3], []])
        self.assertEqual(list(map(len, groups)), [1, 1])
        self._check_groups(e, rs, groups)
        self.assertEqual(e.q1_recheck_calls, 1)
        self.assertEqual(e.q1_recheck_rows, 2)
        self.assertEqual(e.graph_decode_calls, 0)  # extra replay counted separately
        self._check_groups(e, rs, [[t] for t in e.decode_batch(rs)])
        self.assertEqual(e.guard_checked_rows['graph-q1'], 0)
        self.assertEqual(e.guard_checked_rows['prefill'], 0)
        for r in rs:
            e.cache.release(r.kv_slot_id)


if __name__ == '__main__':
    unittest.main()
