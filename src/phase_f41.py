"""F.4.1: existing standalone prefills, with a bounded second FIFO segment.

Audit mode executes exactly the first baseline segment. No model layout,
kernel, chunk boundary, prefix ownership, or speculative policy is replaced.
"""
from time import perf_counter
from math import isfinite

from src.phase_d import PhaseDEngine
from src.execution.f41_policy import (AUDIT, IDLE, BUDGET, plan_chunk,
                                     decide_second, summarize_opportunities)


class PhaseF41Engine(PhaseDEngine):
    def __init__(self, context, variant, *, curve, gap_budget_ms, _executor=None,
                 _clock=perf_counter):
        if variant not in (AUDIT, IDLE, BUDGET):
            raise ValueError(variant)
        if not isfinite(gap_budget_ms) or gap_budget_ms <= 0:
            raise ValueError("Expected a positive, calibrated gap budget")
        self.variant = variant
        self.curve = curve
        self.gap_budget_ms = gap_budget_ms
        self.prefill_rows = []
        super().__init__(context, mode="local", max_draft=4, min_batch_drafts=2,
                         logit_margin=.125, guard_scope="verify", guard_fallback="q1-serial",
                         early_emit=True, defer_recheck_prefill=False, graph_min_batch=None,
                         prefill_aware=True, min_draft_coverage=.35,
                         defer_readmitted_recheck_prefill=True, trace_steps=True,
                         temporal_mode="cooldown", _executor=_executor, _clock=_clock)

    def _prefill_ready(self, request, emit):
        # Phase D has already applied its readmission/recheck deferral.
        # The only changed dispatch is one optional extra prefill here.
        initial_decoders = sum(r.prefill_done for r in self.active.values())
        budget = self.active_chunk if initial_decoders else self.idle_chunk
        pending = [r for r in self.active.values() if not r.prefill_done]
        assert pending[0] is request
        first = plan_chunk(request, budget, self.prefix_cache)
        second_before = plan_chunk(pending[1], budget, self.prefix_cache) if len(pending)>1 else None
        before_tokens = self.executor.prefill_tokens
        started = perf_counter()
        super()._prefill_ready(request, emit)
        first_ms = (perf_counter()-started)*1000
        assert self.executor.prefill_tokens-before_tokens == first["chunk"]

        # Baseline publication precedes commit/release, so this read-only peek
        # sees any newly inserted full 16-token blocks. Never restore a rejected
        # candidate, never admit or bypass an unfinished first request.
        decoders = [r for r in self.active.values() if r.prefill_done]
        second_req = next((r for r in self.active.values() if not r.prefill_done), None)
        cap = self.active_chunk if decoders else self.idle_chunk
        second = plan_chunk(second_req, cap, self.prefix_cache) if second_req is not None else None
        shape_fits = bool(second and first["request_id"] != second["request_id"] and
                          first["chunk"]+second["chunk"] <= budget)
        fresh_hit = bool(shape_fits and second_before and
                         second["request_id"] == second_before["request_id"] and
                         second["prefix_hit"] > second_before["prefix_hit"])
        # Isolate the prefix-publication contribution from an idle->active
        # cap change by calculating the old match with the *new* natural cap.
        old_chunk = (min(cap, len(second_req.prompt_ids)-second_before["old_length"])
                     if fresh_hit else None)
        fresh_fit = bool(fresh_hit and first["chunk"]+old_chunk > budget)

        trace = self.step_trace.current
        times = self.step_trace.last_commit
        now = self.step_trace.clock()
        age = (max((now-times[r.request_id][0])*1000 for r in decoders)
               if decoders and all(r.request_id in times for r in decoders) else None)
        decision, predicted = decide_second(
            variant=self.variant, active_at_start=initial_decoders, first=first, second=second,
            step_budget=budget, active_now=len(decoders), speculative=trace["was_speculative"],
            recheck=self._recheck_this_step, oldest_age_ms=age, curve=self.curve,
            gap_budget_ms=self.gap_budget_ms)
        row = dict(step=self.steps, active_at_start=initial_decoders, active_after_first=len(decoders),
                   admitted_prefills=len(pending), waiting=len(self.waiting), budget=budget,
                   first=first, second_before=second_before, second=second, first_ms=first_ms,
                   shape_fits=shape_fits, fresh_prefix_hit=fresh_hit, fresh_prefix_fit=fresh_fit,
                   oldest_emit_age_ms=age, predicted_gap_ms=predicted, decision=decision,
                   speculative=trace["was_speculative"], recheck=self._recheck_this_step,
                   executed_second=False, second_ms=None)
        if self.variant != AUDIT and decision == "allow":
            before = self.executor.prefill_tokens
            started = perf_counter()
            super()._prefill_ready(second_req, emit)
            row["second_ms"] = (perf_counter()-started)*1000
            assert self.executor.prefill_tokens-before == second["chunk"]
            row["executed_second"] = True
        self.prefill_rows.append(row)
        trace.update(prefill_ms=first_ms+(row["second_ms"] or 0.),
                     f41_segments=2 if row["executed_second"] else 1)

    def get_stats(self):
        stats = super().get_stats()
        rows = self.prefill_rows
        extra = [r for r in rows if r["executed_second"]]
        return {**stats, "f41_variant":self.variant, "f41_gap_budget_ms":self.gap_budget_ms,
                "f41_prefill_rows":rows, "f41_opportunities":summarize_opportunities(rows),
                "f41_extra_segments":len(extra),
                "f41_active_extra_segments":sum(bool(r["active_at_start"]) for r in extra),
                "f41_prefix_enabled_extra_segments":sum(r["fresh_prefix_fit"] for r in extra)}


def make_phase_f41(context, variant, *, curve, gap_budget_ms):
    if getattr(context.target, "_phase_f_fusion", None) is not None:
        raise RuntimeError("F.4.1 requires pristine D.4.3 weights")
    return PhaseF41Engine(context, variant, curve=curve, gap_budget_ms=gap_budget_ms)
