"""Phase F.1/F.2 experiments layered on the unchanged D.4.3 scheduler."""
from dataclasses import asdict
from time import perf_counter

import torch

from src.phase_b_and_c import SimpleLeanExecutor
from src.phase_d import PhaseDEngine, make_phase_d
from src.speculative.numerics import top_two_margin
from src.execution.batched_prefix import BatchedPrefixCache
from src.execution.fused_projections import prepare_fusion
from src.execution.phase_f_config import CONTROL, FROZEN, options


class PhaseFExecutor(SimpleLeanExecutor):
    def __init__(self, context, opts, fusion, *, use_cuda_graph=True):
        self.opts = opts
        self.fusion = fusion
        self.final_prefill_calls = 0
        self.final_prefill_logit_rows = 0
        self.final_prefill_logits_avoided = 0
        super().__init__(context, contiguous_fast_path=True, use_cuda_graph=use_cuda_graph)

    @torch.inference_mode()
    def _selected_forward(self, ids, slot):
        self.cache.begin_forward([slot], ids.shape[1])
        try:
            mask = None if self.cache.old_lengths[0] == 0 or ids.shape[1] == 1 else self.cache.build_attention_mask()
            outputs = self.model(input_ids=ids, position_ids=self.cache.write_positions,
                                 attention_mask={'full_attention': mask},
                                 past_key_values=self.adapter, use_cache=True,
                                 logits_to_keep=1, return_dict=True)
            if outputs.logits.shape[:2] != (1, 1):
                raise RuntimeError("Pinned Qwen2 did not honor logits_to_keep=1")
            self.cache.end_forward()
            return outputs.logits
        except Exception:
            self.cache.abort_forward()
            raise

    @torch.inference_mode()
    def prefill_chunk(self, request, chunk_size=128):
        start = request.prefill_offset
        end = min(start+chunk_size, len(request.prompt_ids))
        final = end == len(request.prompt_ids)
        if not final or not self.opts.selective_logits:
            token = super().prefill_chunk(request, chunk_size)
            if final:
                self.final_prefill_calls += 1
                self.final_prefill_logit_rows += end-start
            return token
        assert start < end and self.cache.get_seq_length(request.kv_slot_id) == start
        if request.prompt_tensor is None:
            request.prompt_tensor = torch.tensor([request.prompt_ids], dtype=torch.long, device=self.device)
        logits = self._selected_forward(request.prompt_tensor[:, start:end], request.kv_slot_id)
        request.prefill_offset = end
        request.prompt_tensor = None
        self.prefill_calls += 1
        self.prefill_tokens += end-start
        self.final_prefill_calls += 1
        self.final_prefill_logit_rows += 1
        self.final_prefill_logits_avoided += end-start-1
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        request.last_token = next_token
        ident = int(next_token.item())
        if self._guard_enabled('prefill', request):
            margin = top_two_margin(logits[:, -1, :]).item()
            corrected = self._maybe_serial_recheck(request, [], [ident], [margin], source='prefill')
            if corrected is not None:
                ident = corrected[0][0]
        return ident

    def _serial_forward(self, ids, cache, kind):
        # Stage B must not inherit the fused GEMM shape. All original weights
        # are contiguous views and the original attention/MLP forwards run.
        with self.fusion.unfused():
            return super()._serial_forward(ids, cache, kind)

    def get_stats(self):
        return {**super().get_stats(), **self.fusion.stats(),
                'final_prefill_calls': self.final_prefill_calls,
                'final_prefill_logit_rows': self.final_prefill_logit_rows,
                'final_prefill_logits_avoided': self.final_prefill_logits_avoided}


class PhaseFEngine(PhaseDEngine):
    def __init__(self, context, opts, fusion, *, _executor=None, **engine_overrides):
        self.opts = opts
        self.early_prefill_emits = 0
        executor = _executor if _executor is not None else PhaseFExecutor(context, opts, fusion)
        super().__init__(context, mode='local', max_draft=4, min_batch_drafts=2,
                         logit_margin=.125, guard_scope='verify', guard_fallback='q1-serial',
                         early_emit=True, defer_recheck_prefill=False, graph_min_batch=None,
                         prefill_aware=True, min_draft_coverage=.35,
                         defer_readmitted_recheck_prefill=True, trace_steps=True,
                         temporal_mode='cooldown', _executor=executor, **engine_overrides)
        if opts.batched_prefix:
            self.prefix_cache = BatchedPrefixCache.adopt(self.prefix_cache)

    def _prefill_ready(self, r, emit):
        if not self.opts.emit_before_copy:
            return super()._prefill_ready(r, emit)
        # Preserve Phase D's cooldown and trace bookkeeping exactly.
        started = perf_counter()
        self._prefill_ran_this_step = True
        if self._recheck_this_step:
            self.recheck_prefill_same_step += 1
        if r.prefill_offset == 0 and self.prefix_cache is not None:
            blocks, matched = self.prefix_cache.match(r.prompt_ids)
            if matched:
                self.prefix_cache.restore_to_slot(self.cache, r.kv_slot_id, blocks)
                r.prefill_offset = matched
        chunk = self.active_chunk if any(req.prefill_done for req in self.active.values()) else self.idle_chunk
        actual = min(chunk, r.remaining_prefill)
        self.chunk_histogram[actual] = self.chunk_histogram.get(actual, 0)+1
        token = self.executor.prefill_chunk(r, chunk)

        def publish_prefix():
            if self.prefix_cache is not None:
                self.prefix_cache.insert_from_slot(self.cache, r.kv_slot_id, r.prompt_ids, r.prefill_offset)

        if token is None:
            publish_prefix()
        else:
            def emit_then_publish(rid, ident):
                emit(rid, ident)
                self.early_prefill_emits += 1
                # commit_many has not yet released the slot (including budget=1).
                publish_prefix()
            self.commit(r, token, emit_then_publish)
        self.step_trace.current.update(prefill_ran=True, prefill_ms=(perf_counter()-started)*1000)

    def get_stats(self):
        stats = super().get_stats()
        if not self.opts.batched_prefix:
            stats.update(prefix_copy_batches=stats['prefix_stored_blocks'],
                         prefix_copy_operations=2*stats['prefix_stored_blocks'],
                         prefix_copy_operations_avoided=0)
        return {**stats, 'phase_f_options': asdict(self.opts),
                'early_prefill_emits': self.early_prefill_emits,
                'prefill_chunk_histogram': dict(self.chunk_histogram)}


def make_phase_f(context, variant, *, base=FROZEN, f41_curve=None, f41_gap_budget_ms=None):
    """Call only within a single-profile experimental worker."""
    from src.execution.f41_policy import AUDIT, VARIANTS as F41
    if variant in (AUDIT, *F41):
        from src.phase_f41 import make_phase_f41
        if base != FROZEN or f41_curve is None or f41_gap_budget_ms is None:
            raise ValueError("F.4.1 requires a frozen D.4.3 base and a measured curve/deadline")
        return make_phase_f41(context, variant, curve=f41_curve, gap_budget_ms=f41_gap_budget_ms)
    if variant in (CONTROL, FROZEN):
        if getattr(context.target, '_phase_f_fusion', None) is not None:
            raise RuntimeError("Control requires a pristine target in a separate worker")
        if variant == CONTROL:
            from src.phase_b_and_c import make_simple
            return make_simple(context, variant)
        return make_phase_d(context, variant)
    opts = options(variant, base)
    fusion = prepare_fusion(context.target, opts.fusion)
    return PhaseFEngine(context, opts, fusion)
