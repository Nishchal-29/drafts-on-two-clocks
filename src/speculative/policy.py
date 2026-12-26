"""Replay-local Phase D.4/D.4.3 policy, independent of torch and benchmark labels."""
import math

D4_EAGER = "phase-d4-eager-early"
D4_GATED = "phase-d4-gated"
D4_GRAPH6 = "phase-d4-gated-graph6"
D4_GRAPH8 = "phase-d4-gated-graph8"
D4_GRAPH_MIN_BATCH = {D4_GRAPH6: 6, D4_GRAPH8: 8}
D4_GATED_VARIANTS = (D4_GATED, D4_GRAPH6, D4_GRAPH8)
D4_VARIANTS = (D4_EAGER, *D4_GATED_VARIANTS)
D43_COOLDOWN = "phase-d43-cooldown"
D43_LATENCY = "phase-d43-latency-aware"
D43_VARIANTS = (D43_COOLDOWN, D43_LATENCY)
D4_PLUS_VARIANTS = (*D4_VARIANTS, *D43_VARIANTS)
D4_PLUS_GATED_VARIANTS = (*D4_GATED_VARIANTS, *D43_VARIANTS)
D43_TEMPORAL_MODES = {D43_COOLDOWN: "cooldown", D43_LATENCY: "latency-aware"}
D43_EARLY_GATE_REASONS = ("active_prefill", "prefill_cooldown", "latency_budget")
DEFAULT_LATENCY_BUDGET_MS = 97.0
INITIAL_VERIFY_MS = 50.0
INITIAL_RECHECK_MS = 35.0
LATENCY_EMA_ALPHA = 0.2


class StageALatencyEstimate:
    """Reserve verify + one Stage A pass, even when no recheck is expected.

    Replay-local floor-clamped EMA. Only actual Stage A calls update the
    recheck estimate; no-recheck batches are not zero-cost samples. Stage B
    serial fallback is deliberately not modeled as a bounded operation.
    """
    def __init__(self):
        self.verify_ms = INITIAL_VERIFY_MS
        self.recheck_ms = INITIAL_RECHECK_MS
        self.verify_samples = 0
        self.recheck_samples = 0

    @staticmethod
    def _update(old, sample, floor):
        if not math.isfinite(sample) or sample < 0:
            raise ValueError("Expected a finite nonnegative measured latency")
        return max(floor, (1 - LATENCY_EMA_ALPHA) * old + LATENCY_EMA_ALPHA * sample)

    def observe(self, verify_ms, recheck_ms=None):
        self.verify_ms = self._update(self.verify_ms, verify_ms, INITIAL_VERIFY_MS)
        self.verify_samples += 1
        if recheck_ms is not None:
            self.recheck_ms = self._update(self.recheck_ms, recheck_ms, INITIAL_RECHECK_MS)
            self.recheck_samples += 1

    def predicted_gap(self, max_emit_age_ms):
        return max_emit_age_ms + self.verify_ms + self.recheck_ms


def max_emit_age_ms(decoding_ids, last_emit_ms, now_ms):
    """Only current decoding rows with an observed emission contribute."""
    return max((max(0.0, now_ms - last_emit_ms[rid])
                for rid in decoding_ids if rid in last_emit_ms), default=0.0)


def temporal_gate_reason(*, has_active_prefill, previous_step_ran_prefill,
                         temporal_mode, predicted_gap_ms=None,
                         latency_budget_ms=DEFAULT_LATENCY_BUDGET_MS):
    """Return an early Q=1 reason, or None to proceed to proposal lookup."""
    if temporal_mode not in D43_TEMPORAL_MODES.values():
        raise ValueError(f"Unknown temporal mode: {temporal_mode}")
    if has_active_prefill:
        return "active_prefill"
    if previous_step_ran_prefill:
        return "prefill_cooldown"
    if temporal_mode == "latency-aware":
        if predicted_gap_ms is None:
            raise ValueError("Latency-aware gate requires a predicted gap")
        if predicted_gap_ms > latency_budget_ms:
            return "latency_budget"
    return None


def speculation_decision(*, total_drafts, proposing_rows, batch_size, min_batch_drafts,
                         has_active_prefill, prefill_aware, min_draft_coverage):
    """Return the first applicable gate reason; 'speculate' means proceed.

    The waiting queue is deliberately not an input. Waiting requests can benefit
    from speculatively finishing the currently admitted decode-only batch.
    """
    assert batch_size > 0 and 0 <= proposing_rows <= batch_size
    assert total_drafts >= proposing_rows
    if total_drafts == 0:
        return "no_drafts"
    if total_drafts < min_batch_drafts:
        return "below_min_drafts"
    if prefill_aware and has_active_prefill:
        return "active_prefill"
    if proposing_rows / batch_size < min_draft_coverage:
        return "low_coverage"
    return "speculate"
