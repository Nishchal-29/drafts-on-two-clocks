"""Phase B stabilization: fixed-shape prefill, optional lean head and admission.
No workload labels, oracle outputs, CUDA-event timing or calibration in the engine.
"""
from collections import deque
from dataclasses import dataclass
import torch
from src.static_executor import StaticModelExecutor
from src.static_request import StaticRequestState


class SimpleLeanExecutor(StaticModelExecutor):
    """Change ONLY intermediate prefill. Final prefill and decode use V2."""
    def __init__(self, context):
        super().__init__(context)
        self.lm_head_calls_avoided = 0

    @torch.inference_mode()
    def prefill_chunk(self, request, chunk_size=128):
        start = request.prefill_offset
        end = min(start + chunk_size, len(request.prompt_ids))
        if end == len(request.prompt_ids):
            return super().prefill_chunk(request, chunk_size=chunk_size)

        assert self.cache.get_seq_length(request.kv_slot_id) == start
        ids = torch.tensor(
            [request.prompt_ids[start:end]],
            dtype=torch.long,
            device=self.device,
        )
        self.cache.begin_forward([request.kv_slot_id], end - start)
        try:
            mask = None if start == 0 else self.cache.build_attention_mask()
            self.model.model(
                input_ids=ids,
                position_ids=self.cache.write_positions,
                attention_mask={"full_attention": mask},
                past_key_values=self.adapter,
                use_cache=True,
                return_dict=True,
            )
            self.cache.end_forward()
        except Exception:
            self.cache.abort_forward()
            raise

        request.prefill_offset = end
        self.prefill_calls += 1
        self.prefill_tokens += end - start
        self.lm_head_calls_avoided += 1
        return None

    def get_stats(self):
        return {**super().get_stats(),
                'lm_head_calls_avoided': self.lm_head_calls_avoided}


@dataclass
class Pending:
    request: StaticRequestState
    bypasses: int = 0


# A small, deterministic slot-residence heuristic; not a measured latency model.
# One chunk is estimated to cost about one decode iteration for ranking purposes.
# Only relative ordering matters. Age fairness uses admissions, not wall time.
def choose_pending(waiting, slot_aware, max_bypasses=2):
    if not slot_aware or len(waiting) <= 1:
        return 0
    # Oldest protected request wins; no repeatedly bypassed request is ignored.
    for i, entry in enumerate(waiting):
        if entry.bypasses >= max_bypasses:
            return i
    return min(range(len(waiting)), key=lambda i: (
        (len(waiting[i].request.prompt_ids) + 127)//128
        + max(0, waiting[i].request.output_tokens-1), i))


class SimplePhaseBEngine:
    def __init__(self, context, *, lean=False, immediate=False,
                 slot_aware=False, _executor=None, active_chunk=128, idle_chunk=128):
        self.max_active = context.max_active
        self.immediate = immediate
        self.slot_aware = slot_aware
        # _executor is dependency injection for CPU unit tests only.
        self.executor = _executor if _executor is not None else (
            SimpleLeanExecutor(context) if lean else StaticModelExecutor(context))
        self.cache = self.executor.cache
        self.waiting = deque()
        self.active = {}
        self.steps = 0
        self.readmissions = 0
        self.priority_admissions = 0
        self.protected_admissions = 0
        self.peak_waiting = 0
        self.active_chunk = active_chunk
        self.idle_chunk = idle_chunk
        self.chunk_histogram = {}

    def enqueue(self, arrivals):
        for a in arrivals:
            self.waiting.append(Pending(StaticRequestState(
                request_id=a['request_id'], arrival_ms=a['arrival_ms'],
                prompt_ids=list(a['prompt_ids']), output_tokens=a['output_tokens'])))
        self.peak_waiting = max(self.peak_waiting, len(self.waiting))

    def admit(self):
        count = 0
        while self.waiting and len(self.active) < self.max_active:
            if self.slot_aware:
                i = choose_pending(self.waiting, True)
                entry = self.waiting[i]
                if entry.bypasses >= 2:
                    self.protected_admissions += 1
                if i:
                    self.priority_admissions += 1
                    # Count only older waiting requests actually bypassed by admission.
                    for j in range(i):
                        self.waiting[j].bypasses += 1
                del self.waiting[i]
            else:
                entry = self.waiting.popleft()
            r = entry.request
            r.kv_slot_id = self.cache.allocate()
            self.active[r.request_id] = r
            count += 1
        return count

    def commit(self, r, token, emit):
        # Token is already host-ready; no scheduling/timing before callback.
        emit(r.request_id, int(token))
        r.emitted_count += 1
        assert self.cache.get_seq_length(r.kv_slot_id) == (
            len(r.prompt_ids) + r.emitted_count - 1)
        if r.is_finished:
            self.cache.release(r.kv_slot_id)
            r.kv_slot_id = -1
            r.last_token = None
            del self.active[r.request_id]

    def step(self, arrivals, emit):
        self.steps += 1
        self.enqueue(arrivals)
        self.admit()
        # Snapshot before prefill: at most one output per request per step.
        decoding = [r for r in self.active.values() if r.prefill_done]
        if decoding:
            tokens = self.executor.decode_batch(decoding)
            for r, token in zip(decoding, tokens, strict=True):
                self.commit(r, token, emit)
        if self.immediate and self.waiting:
            self.readmissions += self.admit()
        # Preserve admission order and finish the oldest prefill. No preemption.
        r = next((r for r in self.active.values() if not r.prefill_done), None)
        if r is not None:
            has_active_streams = any(req.prefill_done for req in self.active.values())
            chunk = self.active_chunk if has_active_streams else self.idle_chunk
            actual = min(chunk, r.remaining_prefill)
            self.chunk_histogram[actual] = self.chunk_histogram.get(actual, 0) + 1

            token = self.executor.prefill_chunk(r, chunk)
            if token is not None:
                self.commit(r, token, emit)

    @property
    def has_work(self):
        return bool(self.active or self.waiting)

    def get_stats(self):
        return {**self.executor.get_stats(), 'steps': self.steps,
                'readmissions': self.readmissions,
                'priority_admissions': self.priority_admissions,
                'protected_admissions': self.protected_admissions,
                'peak_waiting': self.peak_waiting,
                'lm_head_calls_avoided': getattr(self.executor, 'lm_head_calls_avoided', 0)}


CONFIGS = {
    "control":     (False, False, False, 128, 128),
    "safe-b":      (True,  True,  False, 128, 128),  # Phase B baseline (128)
    "lean-256":    (True,  True,  False, 256, 256),  # Always 256
    "lean-256-512":(True,  True,  False, 256, 512),  # 2-tier: 256 active / 512 idle
    "lean-256-768":(True,  True,  False, 256, 768),  # 2-tier: 256 active / 768 idle
}


def make_simple(context, variant='safe-b'):
    lean, immediate, slot_aware, active_chunk, idle_chunk = CONFIGS[variant]
    return SimplePhaseBEngine(context, lean=lean, immediate=immediate,
                              slot_aware=slot_aware, active_chunk=active_chunk, idle_chunk=idle_chunk)
