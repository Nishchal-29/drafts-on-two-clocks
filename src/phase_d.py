"""Phase D: Phase C + padded greedy verification and in-replay n-grams.

D.3 optionally uses fixed B=8/Q=5 graph verification, early emission,
and bounded prefill deferral. D.4 gates speculation on admitted prefill
work and draft coverage, with a limited readmission exception. D.4.3
adds replay-local temporal gates before CPU proposal lookup.
"""
from time import perf_counter
import math

from src.phase_b_and_c import CONFIGS, SimplePhaseBEngine
from src.speculative.ngram import InReplayNGram
from src.speculative.policy import (D4_PLUS_VARIANTS, D4_PLUS_GATED_VARIANTS,
                                    D4_GRAPH_MIN_BATCH, D43_TEMPORAL_MODES,
                                    DEFAULT_LATENCY_BUDGET_MS, StageALatencyEstimate,
                                    max_emit_age_ms, temporal_gate_reason, speculation_decision)
from src.speculative.step_trace import ReplayStepTrace
from src.speculative.verification import draft_budget


class PhaseDEngine(SimplePhaseBEngine):
    def __init__(self, context, *, mode="ngram", max_draft=4, min_batch_drafts=2, logit_margin=0.25,
                 guard_scope="all", guard_fallback="serial",
                 early_emit=False, defer_recheck_prefill=False, graph_min_batch=None,
                 prefill_aware=False, min_draft_coverage=0.0,
                 defer_readmitted_recheck_prefill=False, trace_steps=False,
                 temporal_mode=None, latency_budget_ms=DEFAULT_LATENCY_BUDGET_MS,
                 _clock=perf_counter, _executor=None, **engine_overrides):
        if mode not in ("verify", "local", "ngram"):
            raise ValueError(f"Unknown speculation mode: {mode}")
        if not 1 <= max_draft <= 4 or min_batch_drafts < 1:
            raise ValueError("Expected max_draft in 1..4 and positive min_batch_drafts")
        if logit_margin is not None and (not math.isfinite(logit_margin) or logit_margin < 0):
            raise ValueError("Expected a finite nonnegative FP16 logit margin or None")
        if guard_scope not in ('all', 'verify', 'verify-history', 'off'):
            raise ValueError(f'Unknown guard scope: {guard_scope}')
        if guard_fallback not in ('serial', 'q1-serial'):
            raise ValueError(f'Unknown guard fallback: {guard_fallback}')
        if graph_min_batch is not None and not 1 <= graph_min_batch <= 9:
            raise ValueError("graph_min_batch must be 1..9 (9 means eager only)")
        if not math.isfinite(min_draft_coverage) or not 0 <= min_draft_coverage <= 1:
            raise ValueError("min_draft_coverage must be in [0,1]")
        if temporal_mode is not None and temporal_mode not in D43_TEMPORAL_MODES.values():
            raise ValueError(f"Unknown temporal mode: {temporal_mode}")
        if not math.isfinite(latency_budget_ms) or latency_budget_ms <= 0:
            raise ValueError("Expected a positive finite latency budget")
        super().__init__(context, **{**CONFIGS["phase-c-graph"], **engine_overrides},
                         graph_min_batch=graph_min_batch,
                         _executor=_executor)
        self.mode = mode
        self.early_emit = early_emit
        self.defer_recheck_prefill = defer_recheck_prefill
        self.graph_min_batch = graph_min_batch
        self.prefill_aware = prefill_aware
        self.min_draft_coverage = min_draft_coverage
        self.defer_readmitted_recheck_prefill = defer_readmitted_recheck_prefill
        self.step_trace = ReplayStepTrace() if trace_steps else None
        self.temporal_mode = temporal_mode
        self.latency_budget_ms = latency_budget_ms
        self.latency_estimate = StageALatencyEstimate() if temporal_mode == 'latency-aware' else None
        self._clock = _clock
        self.last_emit_ms = {}
        self._previous_step_ran_prefill = False
        self._prefill_ran_this_step = False
        self.proposal_skipped_batches = 0
        self.proposal_skipped_rows = 0
        self.proposal_lookup_batches = 0
        self.proposal_lookup_rows = 0
        self.latency_gate_checks = 0
        self.latency_gate_max_allowed_gap_ms = 0.0
        self.latency_gate_max_blocked_gap_ms = 0.0
        self.speculative_after_prefill_batches = 0
        self.gate_reason_counts = {}
        self.prefill_gated_drafts = 0
        self.coverage_gated_drafts = 0
        self.speculative_with_active_prefill_batches = 0
        self.speculative_while_waiting_batches = 0
        self.readmit_recheck_deferred_steps = 0
        self.recheck_prefill_same_step = 0
        self._active_prefill_before_decode = 0
        self._readmit_deferred_this_step = False
        self.recheck_steps = 0
        self.prefill_deferred_steps = 0
        self.prefill_forced_after_defer = 0
        self._deferred_last_step = False
        self._deferred_this_step = False
        self._recheck_this_step = False
        if hasattr(self.executor, 'logit_margin'):
            # A zero CLI/engine margin explicitly disables the guard in D.2.1.
            self.executor.logit_margin = logit_margin if logit_margin and guard_scope != 'off' else None
            self.executor.guard_scope = guard_scope
            self.executor.guard_fallback = guard_fallback
        self.max_draft = max_draft
        self.min_batch_drafts = min_batch_drafts
        self.proposer = (None if mode == "verify" else
                         InReplayNGram(max_draft=max_draft, cross_request=mode == "ngram"))
        self._pending_observations = []
        self.proposed_before_gate = 0
        self.gated_drafts = 0
        self.no_draft_batches = 0
        self.below_min_batches = 0
        self.speculative_batches = 0
        self.q1_fallback_batches = 0
        self.proposal_wall_ms = 0.0
        self.verification_wall_ms = 0.0
        self.early_emit_wall_ms = 0.0
        self.fallback_wall_ms = 0.0

    def _on_admitted(self, r):
        if self.proposer is not None:
            self.proposer.observe_prompt(r)

    def commit_many(self, r, tokens, emit):
        previous = len(r.output_ids)
        super().commit_many(r, tokens, emit)
        if self.latency_estimate is not None and r.is_finished:
            self.last_emit_ms.pop(r.request_id, None)
        if self.proposer is not None:
            # Postpone indexing until the step's host-ready callbacks are done.
            self._pending_observations.append((r, previous))

    def _decode_ready(self, decoding, emit):
        started = perf_counter()
        self._active_prefill_before_decode = len(self.active) - len(decoding)
        waiting_count = len(self.waiting)
        reason = None
        age_ms = predicted_gap_ms = None
        estimate = self.latency_estimate
        if self.temporal_mode is not None:
            # Check known scheduling restrictions before touching the n-gram index.
            if estimate is not None and not self._active_prefill_before_decode and not self._previous_step_ran_prefill:
                age_ms = max_emit_age_ms((r.request_id for r in decoding), self.last_emit_ms,
                                        self._clock() * 1000.0)
                predicted_gap_ms = estimate.predicted_gap(age_ms)
                self.latency_gate_checks += 1
            reason = temporal_gate_reason(
                has_active_prefill=bool(self._active_prefill_before_decode),
                previous_step_ran_prefill=self._previous_step_ran_prefill,
                temporal_mode=self.temporal_mode, predicted_gap_ms=predicted_gap_ms,
                latency_budget_ms=self.latency_budget_ms)

        proposals_evaluated = reason is None
        total = proposing_rows = 0
        proposals = None
        if proposals_evaluated:
            proposal_started = perf_counter()
            if self.proposer is None:
                # D.1 diagnostic only; never promote this synthetic proposer.
                proposals = [[r.output_ids[-1]] * draft_budget(r.remaining_output, self.max_draft)
                             for r in decoding]
            else:
                proposals = [self.proposer.propose(r) for r in decoding]
            total = sum(map(len, proposals))
            proposing_rows = sum(bool(draft) for draft in proposals)
            reason = speculation_decision(
                total_drafts=total, proposing_rows=proposing_rows, batch_size=len(decoding),
                min_batch_drafts=self.min_batch_drafts,
                has_active_prefill=bool(self._active_prefill_before_decode),
                prefill_aware=self.prefill_aware, min_draft_coverage=self.min_draft_coverage)
            self.proposal_wall_ms += (perf_counter() - (proposal_started if self.temporal_mode else started)) * 1000
            if self.temporal_mode is not None:
                self.proposal_lookup_batches += 1
                self.proposal_lookup_rows += len(decoding)
        else:
            self.proposal_skipped_batches += 1
            self.proposal_skipped_rows += len(decoding)
        self.gate_reason_counts[reason] = self.gate_reason_counts.get(reason, 0) + 1
        self.proposed_before_gate += total
        if estimate is not None and reason == 'speculate':
            self.latency_gate_max_allowed_gap_ms = max(self.latency_gate_max_allowed_gap_ms, predicted_gap_ms)
        elif reason == 'latency_budget':
            self.latency_gate_max_blocked_gap_ms = max(self.latency_gate_max_blocked_gap_ms, predicted_gap_ms)

        if self.step_trace is not None:
            self.step_trace.current.update(
                batch_size=len(decoding), was_speculative=reason == 'speculate',
                gate_reason=reason, active_prefill_before_decode=self._active_prefill_before_decode,
                waiting_before_decode=waiting_count, total_drafts=total,
                proposing_rows=proposing_rows, draft_coverage=proposing_rows / len(decoding))
            if self.temporal_mode is not None:
                self.step_trace.current.update(
                    proposals_evaluated=proposals_evaluated,
                    previous_step_ran_prefill=self._previous_step_ran_prefill,
                    max_emit_age_ms=age_ms, predicted_gap_ms=predicted_gap_ms,
                    latency_budget_ms=self.latency_budget_ms if estimate is not None else None,
                    estimated_verify_ms=estimate.verify_ms if estimate is not None else None,
                    estimated_recheck_ms=estimate.recheck_ms if estimate is not None else None)

        if estimate is not None:
            # The base scheduler calls this wrapper only for decode-ready rows.
            # Capture each actual emission just before the immediate callback,
            # never at verify completion or the end of the scheduling step.
            # A new prefill-complete row gets a Q1 decode in the cooldown.
            downstream_emit = emit
            def emit(rid, token):
                self.last_emit_ms[rid] = self._clock() * 1000.0
                downstream_emit(rid, token)
        decode_started = started
        if reason != 'speculate':
            # Do not run an eager verification pass for an empty/tiny batch of
            # drafts: keep Phase C's one-token CUDA Graph fast path.
            self.no_draft_batches += int(proposals_evaluated and total == 0)
            self.below_min_batches += int(reason == 'below_min_drafts')
            if reason == 'active_prefill':
                self.prefill_gated_drafts += total
            elif reason == 'low_coverage':
                self.coverage_gated_drafts += total
            self.gated_drafts += total
            self.q1_fallback_batches += 1
            started = perf_counter()
            tokens = self.executor.decode_batch(decoding)
            self.fallback_wall_ms += (perf_counter() - started) * 1000
            for r, token in zip(decoding, tokens, strict=True):
                self.commit(r, token, emit)
        else:
            self.speculative_batches += 1
            if self.temporal_mode is not None:
                self.speculative_after_prefill_batches += int(self._previous_step_ran_prefill)
            self.speculative_with_active_prefill_batches += int(bool(self._active_prefill_before_decode))
            self.speculative_while_waiting_batches += int(waiting_count > 0)
            started = perf_counter()
            before = self._recheck_count()
            if estimate is not None:
                before_verify, before_stage_a, before_stage_a_calls = self._latency_counters()
            if self.early_emit:
                callback_ms = 0.0

                def commit_ready(r, group):
                    nonlocal callback_ms
                    began = perf_counter()
                    self.commit_many(r, group, emit)
                    callback_ms += (perf_counter() - began) * 1000

                self.executor.verify_batch(decoding, proposals, on_group=commit_ready)
                self.early_emit_wall_ms += callback_ms
                self.verification_wall_ms += (perf_counter() - started) * 1000 - callback_ms
            else:
                groups = self.executor.verify_batch(decoding, proposals)
                self.verification_wall_ms += (perf_counter() - started) * 1000
                for r, group in zip(decoding, groups, strict=True):
                    self.commit_many(r, group, emit)
            self._recheck_this_step = self._recheck_count() > before
            self.recheck_steps += int(self._recheck_this_step)
            if estimate is not None:
                after_verify, after_stage_a, after_stage_a_calls = self._latency_counters()
                estimate.observe(after_verify - before_verify,
                                 after_stage_a - before_stage_a if after_stage_a_calls > before_stage_a_calls else None)
        if self.step_trace is not None:
            self.step_trace.current["decode_ms"] = (perf_counter() - decode_started) * 1000

    def _recheck_count(self):
        return (getattr(self.executor, 'q1_recheck_calls', 0)
                + getattr(self.executor, 'serial_target_calls', 0))

    def _should_defer_prefill(self, request):
        # D.4: decoding saw no unfinished admitted prefill, but it released a
        # slot that was immediately filled by a waiting request. Only defer
        # this newly readmitted first chunk if verification also ran a recheck.
        # On the next step the request is already admitted, so this exception
        # cannot defer it again (D.4.2 also falls back to ordinary Q=1).
        if (self.defer_readmitted_recheck_prefill and self._recheck_this_step
                and self._active_prefill_before_decode == 0 and request.prefill_offset == 0):
            self.readmit_recheck_deferred_steps += 1
            self.prefill_deferred_steps += 1
            self._readmit_deferred_this_step = True
            self._deferred_this_step = True
            return True
        if not self.defer_recheck_prefill or not self._recheck_this_step:
            return False
        # At most one skipped prefill per consecutive pair of steps.
        if self._deferred_last_step:
            self.prefill_forced_after_defer += 1
            return False
        self.prefill_deferred_steps += 1
        self._deferred_this_step = True
        return True

    def _prefill_ready(self, request, emit):
        if self.temporal_mode is not None:
            self._prefill_ran_this_step = True
        if self._recheck_this_step:
            self.recheck_prefill_same_step += 1
        if self.step_trace is None:
            return super()._prefill_ready(request, emit)
        started = perf_counter()
        super()._prefill_ready(request, emit)
        self.step_trace.current.update(prefill_ran=True, prefill_ms=(perf_counter() - started) * 1000)

    def _trace_counters(self):
        ex = self.executor
        return (
            getattr(ex, 'eager_verify_wall_ms', 0.0) + getattr(ex, 'graph_verify_wall_ms', 0.0),
            getattr(ex, 'q1_recheck_wall_ms', 0.0) + getattr(ex, 'serial_recheck_wall_ms', 0.0),
            getattr(ex, 'q1_recheck_calls', 0), getattr(ex, 'serial_target_calls', 0),
        )

    def _latency_counters(self):
        # Only fast target verification and Stage A time; Stage B is unbounded.
        ex = self.executor
        return (getattr(ex, 'eager_verify_wall_ms', 0.0) + getattr(ex, 'graph_verify_wall_ms', 0.0),
                getattr(ex, 'q1_recheck_wall_ms', 0.0), getattr(ex, 'q1_recheck_calls', 0))

    def step(self, arrivals, emit):
        self._prefill_ran_this_step = False
        self._deferred_this_step = False
        self._recheck_this_step = False
        self._readmit_deferred_this_step = False
        self._active_prefill_before_decode = 0
        if self.step_trace is not None:
            trace = self.step_trace.begin(self.steps + 1, len(arrivals))
            before_verify, before_recheck, before_q1, before_serial = self._trace_counters()
            before_admit = self.readmissions
            super().step(arrivals, lambda rid, token: self.step_trace.emit(rid, token, emit))
        else:
            super().step(arrivals, emit)
        self._deferred_last_step = self._deferred_this_step
        self._previous_step_ran_prefill = self._prefill_ran_this_step
        if self.proposer is not None:
            for r, previous in self._pending_observations:
                self.proposer.observe_committed(r, previous)
            self._pending_observations.clear()
        if self.step_trace is not None:
            after_verify, after_recheck, after_q1, after_serial = self._trace_counters()
            trace.update(
                verify_ms=after_verify - before_verify, recheck_ms=after_recheck - before_recheck,
                q1_recheck_calls=after_q1 - before_q1, serial_target_calls=after_serial - before_serial,
                readmissions=self.readmissions - before_admit, prefill_deferred=self._deferred_this_step,
                readmit_recheck_deferred=self._readmit_deferred_this_step)
            self.step_trace.end()

    def get_stats(self):
        stats = {
            **super().get_stats(),
            "speculation_mode": self.mode,
            "early_emit": self.early_emit,
            "defer_recheck_prefill": self.defer_recheck_prefill,
            "graph_min_batch": self.graph_min_batch,
            "prefill_aware": self.prefill_aware,
            "min_draft_coverage": self.min_draft_coverage,
            "defer_readmitted_recheck_prefill": self.defer_readmitted_recheck_prefill,
            "gate_reason_counts": dict(self.gate_reason_counts),
            "prefill_gated_drafts": self.prefill_gated_drafts,
            "coverage_gated_drafts": self.coverage_gated_drafts,
            "speculative_with_active_prefill_batches": self.speculative_with_active_prefill_batches,
            "speculative_while_waiting_batches": self.speculative_while_waiting_batches,
            "readmit_recheck_deferred_steps": self.readmit_recheck_deferred_steps,
            "recheck_prefill_same_step": self.recheck_prefill_same_step,
            "recheck_steps": self.recheck_steps,
            "prefill_deferred_steps": self.prefill_deferred_steps,
            "prefill_forced_after_defer": self.prefill_forced_after_defer,
            "max_draft": self.max_draft,
            "min_batch_drafts": self.min_batch_drafts,
            "proposed_before_gate": self.proposed_before_gate,
            "gated_drafts": self.gated_drafts,
            "no_draft_batches": self.no_draft_batches,
            "below_min_batches": self.below_min_batches,
            "speculative_batches": self.speculative_batches,
            "q1_fallback_batches": self.q1_fallback_batches,
            "proposal_wall_ms": self.proposal_wall_ms,
            "verification_wall_ms": self.verification_wall_ms,
            "early_emit_wall_ms": self.early_emit_wall_ms,
            "fallback_wall_ms": self.fallback_wall_ms,
        }
        if self.proposer is not None:
            stats.update(self.proposer.get_stats())
        if self.step_trace is not None:
            stats.update(self.step_trace.get_stats())
        if self.temporal_mode is not None:
            estimate = self.latency_estimate
            stats.update(
                temporal_mode=self.temporal_mode,
                latency_budget_ms=self.latency_budget_ms if estimate is not None else None,
                proposal_skipped_batches=self.proposal_skipped_batches,
                proposal_skipped_rows=self.proposal_skipped_rows,
                proposal_lookup_batches=self.proposal_lookup_batches,
                proposal_lookup_rows=self.proposal_lookup_rows,
                latency_gate_checks=self.latency_gate_checks,
                latency_gate_max_allowed_gap_ms=self.latency_gate_max_allowed_gap_ms,
                latency_gate_max_blocked_gap_ms=self.latency_gate_max_blocked_gap_ms,
                speculative_after_prefill_batches=self.speculative_after_prefill_batches,
                estimated_verify_ms=estimate.verify_ms if estimate is not None else None,
                estimated_recheck_ms=estimate.recheck_ms if estimate is not None else None,
                latency_verify_samples=estimate.verify_samples if estimate is not None else 0,
                latency_recheck_samples=estimate.recheck_samples if estimate is not None else 0,
                last_emit_tracked_rows=len(self.last_emit_ms))
        return stats


PHASE_D_VARIANTS = ("phase-d-verify", "phase-d-ngram-local", "phase-d-ngram",
                    "phase-d21-fixed", "phase-d3-graph", *D4_PLUS_VARIANTS)
_DEFAULT_MARGIN = object()


def make_phase_d(context, variant="phase-d-ngram", *, max_draft=4, min_batch_drafts=2, logit_margin=_DEFAULT_MARGIN,
                 guard_scope=None, guard_fallback=None, graph_min_batch=4,
                 min_draft_coverage=0.35, latency_budget_ms=DEFAULT_LATENCY_BUDGET_MS):
    modes = dict.fromkeys(PHASE_D_VARIANTS, "local")
    modes.update({"phase-d-verify": "verify", "phase-d-ngram": "ngram"})
    mode = modes[variant]
    d4 = variant in D4_PLUS_VARIANTS
    gated = variant in D4_PLUS_GATED_VARIANTS
    temporal_mode = D43_TEMPORAL_MODES.get(variant)
    # D.4.3 also gets the fixed verify-only policy when constructed directly.
    # Preserve historical defaults for every earlier variant.
    if logit_margin is _DEFAULT_MARGIN:
        logit_margin = 0.125 if temporal_mode else 0.25
    if guard_scope is None:
        guard_scope = 'verify' if temporal_mode else 'all'
    if guard_fallback is None:
        guard_fallback = 'q1-serial' if temporal_mode else 'serial'
    return PhaseDEngine(context, mode=mode, max_draft=max_draft,
                        min_batch_drafts=1 if mode == "verify" else min_batch_drafts,
                        logit_margin=logit_margin, guard_scope=guard_scope, guard_fallback=guard_fallback,
                        early_emit=d4 or variant in ("phase-d21-fixed", "phase-d3-graph"),
                        defer_recheck_prefill=variant in ("phase-d21-fixed", "phase-d3-graph"),
                        graph_min_batch=graph_min_batch if variant == "phase-d3-graph" else D4_GRAPH_MIN_BATCH.get(variant),
                        prefill_aware=gated, min_draft_coverage=min_draft_coverage if gated else 0.0,
                        defer_readmitted_recheck_prefill=d4, trace_steps=d4,
                        temporal_mode=temporal_mode, latency_budget_ms=latency_budget_ms)
