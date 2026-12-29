from collections import deque
from dataclasses import dataclass
import torch
from src.static_executor import StaticModelExecutor
from src.static_request import StaticRequestState
from src.cuda_graph_decoder import CUDAGraphDecoder, get_shared_graph_runtime
from src.prefix_cache import InReplayPrefixCache

class SimpleLeanExecutor(StaticModelExecutor):
    def __init__(self, context, *, contiguous_fast_path=False, use_cuda_graph=False, graph_min_batch=None):
        if use_cuda_graph:
            runtime = get_shared_graph_runtime(
                model=context.target,
                max_active=context.max_active,
                max_seq_len=848 if graph_min_batch is not None else 840,
                dtype=next(context.target.parameters()).dtype,
                device=context.device,
                contiguous_fast_path=contiguous_fast_path,
                use_verify_graph=graph_min_batch is not None,
            )
            cache_mgr, graph_decoder = runtime[:2]
            super().__init__(context, cache_manager=cache_mgr)
            self.graph_decoder = graph_decoder
            self.graph_verifier = runtime[2] if graph_min_batch is not None else None
            self.graph_min_batch = graph_min_batch
        else:
            super().__init__(context)
            self.cache.contiguous_fast_path = contiguous_fast_path
            self.graph_decoder = None
            
        self.lm_head_calls_avoided = 0
        self.graph_decode_calls = 0

    @torch.inference_mode()
    def prefill_chunk(self, request, chunk_size=128):
        start = request.prefill_offset
        end = min(start + chunk_size, len(request.prompt_ids))
        if end == len(request.prompt_ids):
            tok = super().prefill_chunk(request, chunk_size=chunk_size)
            request.prompt_tensor = None
            return tok

        assert self.cache.get_seq_length(request.kv_slot_id) == start
        if request.prompt_tensor is not None:
            ids = request.prompt_tensor[:, start:end]
        else:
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

    @torch.inference_mode()
    def _raw_q1_recheck(self, requests):
        if self.graph_decoder is not None:
            return self.graph_decoder.decode_batch(requests, return_margins=True)
        return super()._raw_q1_recheck(requests)

    @torch.inference_mode()
    def decode_batch(self, requests):
        if not requests:
            return []
        if self.graph_decoder is not None:
            guarded = [self._guard_enabled('graph-q1', r) for r in requests]
            if not any(guarded):
                token_ids = self.graph_decoder.decode_batch(requests)
            else:
                token_ids, margins = self.graph_decoder.decode_batch(requests, return_margins=True)
                for i, req in enumerate(requests):
                    if not guarded[i]:
                        continue
                    corrected = self._maybe_serial_recheck(req, [], [token_ids[i]], [margins[i]], source='graph-q1')
                    if corrected is not None:
                        token_ids[i] = corrected[0][0]
            b = len(requests)
            self.decode_calls += 1
            self.decode_tokens += b
            self.graph_decode_calls += 1
            self.decode_batch_histogram[b] = self.decode_batch_histogram.get(b, 0) + 1
            return token_ids
        return super().decode_batch(requests)

    def get_stats(self):
        return {
            **super().get_stats(),
            "lm_head_calls_avoided": self.lm_head_calls_avoided,
            "graph_decode_calls": self.graph_decode_calls,
        }

@dataclass
class Pending:
    request: StaticRequestState
    bypasses: int = 0

def choose_pending(waiting, slot_aware, max_bypasses=2):
    if not slot_aware or len(waiting) <= 1:
        return 0
    for i, entry in enumerate(waiting):
        if entry.bypasses >= max_bypasses:
            return i
    return min(range(len(waiting)), key=lambda i: (
        (len(waiting[i].request.prompt_ids) + 127)//128
        + max(0, waiting[i].request.output_tokens-1), i))


class SimplePhaseBEngine:
    def __init__(self, context, *, lean=False, immediate=False, slot_aware=False, active_chunk=128, idle_chunk=128, prestage_prompts=False, contiguous_fast_path=False, use_cuda_graph=False, _executor=None, prefix_cache=False, graph_min_batch=None):
        self.max_active = context.max_active
        self.immediate = immediate
        self.slot_aware = slot_aware
        self.active_chunk = active_chunk
        self.idle_chunk = idle_chunk
        self.prestage_prompts = prestage_prompts

        self.executor = (
            _executor
            if _executor is not None
            else (
                SimpleLeanExecutor(
                    context,
                    contiguous_fast_path=contiguous_fast_path,
                    use_cuda_graph=use_cuda_graph,
                    graph_min_batch=graph_min_batch,
                )
                if lean
                else StaticModelExecutor(context)
            )
        )
        self.cache = self.executor.cache
        self.waiting = deque()
        self.active = {}
        self.steps = 0
        self.readmissions = 0
        self.priority_admissions = 0
        self.protected_admissions = 0
        self.peak_waiting = 0
        self.chunk_histogram = {}
        self.prefix_cache = (
            InReplayPrefixCache(
                num_layers=self.cache.num_layers,
                num_kv_heads=self.cache.num_kv_heads,
                head_dim=self.cache.head_dim,
                block_size=16,
                max_blocks=1152,
                dtype=self.cache.dtype,
                device=self.cache.device,
            )
            if (prefix_cache and hasattr(self.cache, "k_cache"))
            else None
        )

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
            if self.prestage_prompts and hasattr(self.executor, "device"):
                r.prompt_tensor = torch.tensor(
                    [r.prompt_ids],
                    dtype=torch.long,
                    device=self.executor.device,
                )
            self.active[r.request_id] = r
            self._on_admitted(r)
            count += 1
        return count

    def _on_admitted(self, r):
        """Extension point for replay-local metadata; no-op in Phase B/C."""

    def commit(self, r, token, emit):
        self.commit_many(r, [token], emit)

    def commit_many(self, r, tokens, emit):
        # The executor has already advanced/rolled back KV for the entire group.
        # Check the final invariant, not the intermediate callback positions.
        assert 1 <= len(tokens) <= min(8, r.remaining_output)
        assert len(r.output_ids) == r.emitted_count
        assert self.cache.get_seq_length(r.kv_slot_id) == (
            len(r.prompt_ids) + r.emitted_count + len(tokens) - 1)
        for token in tokens:
            token = int(token)
            emit(r.request_id, token)
            r.output_ids.append(token)
            r.emitted_count += 1
        if r.is_finished:
            self.cache.release(r.kv_slot_id)
            r.kv_slot_id = -1
            r.last_token = None
            r.reference_cache = None
            r.reference_token = None
            r.reference_count = 0
            del self.active[r.request_id]

    def _decode_ready(self, decoding, emit):
        tokens = self.executor.decode_batch(decoding)
        for r, token in zip(decoding, tokens, strict=True):
            self.commit(r, token, emit)

    def _should_defer_prefill(self, request):
        return False

    def _prefill_ready(self, r, emit):
        """Run one ordinary prefill chunk, including prefix cache maintenance."""
        if r.prefill_offset == 0 and self.prefix_cache is not None:
            block_ids, matched_tokens = self.prefix_cache.match(r.prompt_ids)
            if matched_tokens > 0:
                self.prefix_cache.restore_to_slot(self.cache, r.kv_slot_id, block_ids)
                r.prefill_offset = matched_tokens

        has_active_streams = any(req.prefill_done for req in self.active.values())
        chunk = self.active_chunk if has_active_streams else self.idle_chunk
        actual = min(chunk, r.remaining_prefill)
        self.chunk_histogram[actual] = (self.chunk_histogram.get(actual, 0) + 1)
        token = self.executor.prefill_chunk(r, chunk)

        if self.prefix_cache is not None:
            self.prefix_cache.insert_from_slot(self.cache, r.kv_slot_id, r.prompt_ids, r.prefill_offset)
        if token is not None:
            self.commit(r, token, emit)

    def step(self, arrivals, emit):
        self.steps += 1
        self.enqueue(arrivals)
        self.admit()
        decoding = [r for r in self.active.values() if r.prefill_done]
        if decoding:
            self._decode_ready(decoding, emit)
        if self.immediate and self.waiting:
            self.readmissions += self.admit()
        r = next((r for r in self.active.values() if not r.prefill_done), None)
        if r is not None and not self._should_defer_prefill(r):
            self._prefill_ready(r, emit)

    @property
    def has_work(self):
        return bool(self.active or self.waiting)

    def get_stats(self):
        stats = {
            **self.executor.get_stats(),
            "steps": self.steps,
            "readmissions": self.readmissions,
            "priority_admissions": self.priority_admissions,
            "protected_admissions": self.protected_admissions,
            "peak_waiting": self.peak_waiting,
            "lm_head_calls_avoided": getattr(
                self.executor, "lm_head_calls_avoided", 0
            ),
        }
        if self.prefix_cache is not None:
            stats.update(self.prefix_cache.get_stats())
        return stats


CONFIGS = {
    "control": dict(
        lean=False, immediate=False, slot_aware=False,
        active_chunk=128, idle_chunk=128,
        prestage_prompts=False, contiguous_fast_path=False, use_cuda_graph=False,
    ),
    "safe-b": dict(
        lean=True, immediate=True, slot_aware=False,
        active_chunk=128, idle_chunk=128,
        prestage_prompts=False, contiguous_fast_path=False, use_cuda_graph=False,
    ),
    "lean-256": dict(
        lean=True, immediate=True, slot_aware=False,
        active_chunk=256, idle_chunk=256,
        prestage_prompts=False, contiguous_fast_path=False, use_cuda_graph=False,
    ),
    "lean-256-512": dict(
        lean=True, immediate=True, slot_aware=False,
        active_chunk=256, idle_chunk=512,
        prestage_prompts=False, contiguous_fast_path=False, use_cuda_graph=False,
    ),
    "bplus-fast": dict(
        lean=True, immediate=True, slot_aware=False,
        active_chunk=256, idle_chunk=512,
        prestage_prompts=True, contiguous_fast_path=True, use_cuda_graph=False,
    ),
    "bplus-graph": dict(
        lean=True, immediate=True, slot_aware=False,
        active_chunk=256, idle_chunk=512,
        prestage_prompts=True, contiguous_fast_path=True, use_cuda_graph=True,
    ),
    "phase-c": dict(
        lean=True, immediate=True, slot_aware=False,
        active_chunk=256, idle_chunk=512,
        prestage_prompts=True, contiguous_fast_path=True,
        use_cuda_graph=False, 
        prefix_cache=True,
    ),
    "phase-c-graph": dict(
        lean=True,
        immediate=True,
        slot_aware=False,
        active_chunk=256,
        idle_chunk=512,
        prestage_prompts=True,
        contiguous_fast_path=True,
        use_cuda_graph=True,
        prefix_cache=True,
    ),
}

def make_simple(context, variant="bplus-graph"):
    return SimplePhaseBEngine(context, **CONFIGS[variant])
