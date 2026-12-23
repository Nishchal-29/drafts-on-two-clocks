"""D.1/D.2: Phase C + padded greedy verification and in-replay n-grams.

Only Q=1 uses the existing CUDA Graph. Q>1 is intentionally eager until D.3
passes its own exactness gate. There is no draft LLM or adaptive policy here.
"""
from time import perf_counter
import math

from src.phase_b_and_c import CONFIGS, SimplePhaseBEngine
from src.speculative.ngram import InReplayNGram
from src.speculative.verification import draft_budget


class PhaseDEngine(SimplePhaseBEngine):
    def __init__(self, context, *, mode="ngram", max_draft=4, min_batch_drafts=2, logit_margin=0.25,
                 _executor=None, **engine_overrides):
        if mode not in ("verify", "local", "ngram"):
            raise ValueError(f"Unknown speculation mode: {mode}")
        if not 1 <= max_draft <= 4 or min_batch_drafts < 1:
            raise ValueError("Expected max_draft in 1..4 and positive min_batch_drafts")
        if not math.isfinite(logit_margin) or logit_margin < 0:
            raise ValueError("Expected a finite nonnegative FP16 logit margin")
        super().__init__(context, **{**CONFIGS["phase-c-graph"], **engine_overrides},
                         _executor=_executor)
        self.mode = mode
        if hasattr(self.executor, 'logit_margin'):
            self.executor.logit_margin = logit_margin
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
        self.fallback_wall_ms = 0.0

    def _on_admitted(self, r):
        if self.proposer is not None:
            self.proposer.observe_prompt(r)

    def commit_many(self, r, tokens, emit):
        previous = len(r.output_ids)
        super().commit_many(r, tokens, emit)
        if self.proposer is not None:
            # Postpone indexing until the step's host-ready callbacks are done.
            self._pending_observations.append((r, previous))

    def _decode_ready(self, decoding, emit):
        started = perf_counter()
        if self.proposer is None:
            # D.1 diagnostic only: repeat the last committed ID, forcing Q>1
            # without consulting an oracle/future tokens. Never promote this
            # synthetic proposer as the final optimized engine.
            proposals = [[r.output_ids[-1]] * draft_budget(r.remaining_output, self.max_draft)
                         for r in decoding]
        else:
            proposals = [self.proposer.propose(r) for r in decoding]
        total = sum(map(len, proposals))
        self.proposed_before_gate += total
        self.proposal_wall_ms += (perf_counter() - started) * 1000

        if total == 0 or total < self.min_batch_drafts:
            # Do not run an eager verification pass for an empty/tiny batch of
            # drafts: keep Phase C's one-token CUDA Graph fast path.
            self.no_draft_batches += int(total == 0)
            self.below_min_batches += int(total > 0)
            self.gated_drafts += total
            self.q1_fallback_batches += 1
            started = perf_counter()
            tokens = self.executor.decode_batch(decoding)
            self.fallback_wall_ms += (perf_counter() - started) * 1000
            for r, token in zip(decoding, tokens, strict=True):
                self.commit(r, token, emit)
        else:
            self.speculative_batches += 1
            started = perf_counter()
            groups = self.executor.verify_batch(decoding, proposals)
            self.verification_wall_ms += (perf_counter() - started) * 1000
            for r, group in zip(decoding, groups, strict=True):
                self.commit_many(r, group, emit)

    def step(self, arrivals, emit):
        super().step(arrivals, emit)
        if self.proposer is not None:
            for r, previous in self._pending_observations:
                self.proposer.observe_committed(r, previous)
            self._pending_observations.clear()

    def get_stats(self):
        stats = {
            **super().get_stats(),
            "speculation_mode": self.mode,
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
            "fallback_wall_ms": self.fallback_wall_ms,
        }
        if self.proposer is not None:
            stats.update(self.proposer.get_stats())
        return stats


PHASE_D_VARIANTS = ("phase-d-verify", "phase-d-ngram-local", "phase-d-ngram")


def make_phase_d(context, variant="phase-d-ngram", *, max_draft=4, min_batch_drafts=2, logit_margin=0.25):
    modes = dict(zip(PHASE_D_VARIANTS, ("verify", "local", "ngram"), strict=True))
    mode = modes[variant]
    return PhaseDEngine(context, mode=mode, max_draft=max_draft,
                        min_batch_drafts=1 if mode == "verify" else min_batch_drafts,
                        logit_margin=logit_margin)
