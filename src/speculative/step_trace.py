"""Bounded, host-clock replay diagnostics; no GPU synchronization or policy inputs."""
from time import perf_counter


class ReplayStepTrace:
    """Retain the slowest step and both boundary steps of each row's worst gap.

    No workload labels enter the engine. The benchmark runner may select a
    designated steady row from these records *after* a timed replay.
    """
    def __init__(self, clock=perf_counter):
        self.clock = clock
        self.current = None
        self.worst_step = None
        self.last_commit = {}
        self.worst_gaps = {}

    def begin(self, step, arrivals):
        assert self.current is None
        self.started = self.clock()
        self.current = dict(step=step, arrivals=arrivals, batch_size=0,
                            was_speculative=False, gate_reason="no_decode",
                            active_prefill_before_decode=None, waiting_before_decode=None,
                            total_drafts=0, proposing_rows=0, draft_coverage=0.0,
                            decode_ms=0.0, verify_ms=0.0, recheck_ms=0.0,
                            prefill_ms=0.0, prefill_ran=False, prefill_deferred=False,
                            readmissions=0)
        return self.current

    def emit(self, rid, token, callback):
        # Timestamp just before handing the token to the driver. Never wait for
        # another row or perform trace processing before the ready callback.
        now = self.clock()
        callback(rid, token)
        previous = self.last_commit.get(rid)
        index = 0 if previous is None else previous[1] + 1
        offset = (now - self.started) * 1000
        if previous is not None:
            previous_time, previous_index, previous_step, previous_offset = previous
            gap = (now - previous_time) * 1000
            if rid not in self.worst_gaps or gap > self.worst_gaps[rid]["gap_ms"]:
                self.worst_gaps[rid] = dict(
                    gap_ms=gap, previous_token_index=previous_index,
                    token_index=index, previous_step=previous_step,
                    current_step=self.current, previous_offset_ms=previous_offset,
                    current_offset_ms=offset)
        self.last_commit[rid] = (now, index, self.current, offset)

    def end(self):
        self.current["step_ms"] = (self.clock() - self.started) * 1000
        if self.worst_step is None or self.current["step_ms"] > self.worst_step["step_ms"]:
            self.worst_step = self.current
        self.current = None

    def get_stats(self):
        return dict(worst_step_trace=self.worst_step,
                    worst_gap_trace_by_request=self.worst_gaps)
