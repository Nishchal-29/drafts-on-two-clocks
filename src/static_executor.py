import math
from time import perf_counter
import torch
from src.kv_cache import StaticKVCacheManager, SlotCacheAdapter
from src.speculative.verification import draft_budget, greedy_commit, needs_serial_check, q1_resolves
from src.speculative.numerics import top_two_margin

class StaticModelExecutor:
    def __init__(self, context, cache_manager=None):
        self.model = context.target
        self.device = context.device
        self.config = self.model.config

        assert all(t == "full_attention" for t in self.config.layer_types), "Sliding attention is not supported"
        if cache_manager is not None:
            self.cache = cache_manager
        else:
            self.cache = StaticKVCacheManager(
                config=self.config,
                max_active=context.max_active,
                max_seq_len=840,
                dtype=next(self.model.parameters()).dtype,
                device=self.device,
            )

        self.adapter = SlotCacheAdapter(self.cache)
        self.prefill_calls = 0
        self.prefill_tokens = 0

        self.decode_calls = 0
        self.decode_tokens = 0
        self.decode_batch_histogram = {}
        self.verify_calls = 0
        self.graph_verify_calls = 0
        self.eager_verify_calls = 0
        self.graph_verify_batch_histogram = {}
        self.eager_verify_batch_histogram = {}
        self.graph_verify_wall_ms = 0.0
        self.eager_verify_wall_ms = 0.0
        self.graph_verify_physical_tokens = 0
        self.graph_verify_inactive_tokens = 0
        self.verify_physical_q_histogram = {}
        self.early_emit_groups = 0
        self.early_emit_tokens = 0
        self.verify_q_histogram = {}
        self.verify_input_tokens = 0
        self.verify_proposed_tokens = 0
        self.verify_accepted_tokens = 0
        self.verify_committed_tokens = 0
        self.verify_padding_tokens = 0
        self.verify_rolled_back_positions = 0
        # Disabled for existing Phase A/B/C. Phase D enables the guard.
        self.logit_margin = None
        self.guard_scope = 'all'  # legacy D.1/D.2 behavior
        self.guard_fallback = 'serial'
        self.q1_recheck_calls = 0
        self.q1_recheck_rows = 0
        self.q1_recheck_resolved_rows = 0
        self.q1_recheck_escalated_rows = 0
        self.q1_recheck_changed_first = 0
        self.q1_recheck_wall_ms = 0.0
        self.serial_recheck_wall_ms = 0.0
        self.guard_checked_rows = {'prefill': 0, 'graph-q1': 0, 'eager-q1': 0, 'padded-verify': 0}
        self.serial_guard_sources = dict.fromkeys(self.guard_checked_rows, 0)
        self.serial_recheck_rows = 0
        self.serial_changed_groups = 0
        self.serial_target_calls = 0
        self.serial_prefill_calls = 0
        self.serial_catchup_calls = 0
        self.serial_decode_calls = 0
        self.serial_corrections = []
        self.decision_trace = {}

    def _guard_enabled(self, source, req=None):
        if self.logit_margin is None or self.guard_scope == 'off':
            return False
        if self.guard_scope == 'all' or source == 'padded-verify':
            return True
        return (self.guard_scope == 'verify-history' and source in ('graph-q1', 'eager-q1')
                and req is not None and req.speculative_kv)

    @torch.inference_mode()
    def _raw_q1_recheck(self, requests):
        """One Q=1 target call on rolled-back rows; not a scheduler round.

        SimpleLeanExecutor overrides this with the existing fixed-8 graph.
        No recursive decode/guard call, no host commits, no extra graph pool.
        """
        inputs = torch.cat([r.last_token for r in requests], dim=0)
        logits = self._forward(inputs, [r.kv_slot_id for r in requests])[:, -1, :]
        tokens = logits.argmax(dim=-1, keepdim=True)
        ids, margins = tokens[:, 0].tolist(), top_two_margin(logits).tolist()
        for i, req in enumerate(requests):
            req.last_token = tokens[i:i+1]
        return ids, margins

    def _serial_forward(self, ids, cache, kind):
        """The same pinned target's normal single-request FP16 forward."""
        out = self.model(input_ids=ids, past_key_values=cache,
                         use_cache=True, return_dict=True)
        self.serial_target_calls += 1
        if kind == 'prefill':
            self.serial_prefill_calls += 1
        elif kind == 'catchup':
            self.serial_catchup_calls += 1
        else:
            self.serial_decode_calls += 1
        return out

    @torch.inference_mode()
    def _serial_verify(self, req, draft):
        """Re-evaluate an ambiguous decision with reference-shaped target calls.

        This is runtime inference, not access to benchmark oracle outputs.
        Rebuild from the admitted prompt in 128-token chunks, then consume
        only committed history. Retain a lazy per-request reference cache so
        later rechecks only catch up from the last reference position.
        """
        history = req.output_ids
        n = len(history)
        cache, token, count = req.reference_cache, req.reference_token, req.reference_count
        if cache is None:
            assert count == 0 and token is None
            for start in range(0, len(req.prompt_ids), 128):
                ids = torch.tensor([req.prompt_ids[start:start+128]], dtype=torch.long, device=self.device)
                out = self._serial_forward(ids, cache, 'prefill')
                cache = out.past_key_values
            token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            count = 1

        if n == 0:  # final prefill predicted the first output token
            assert count == 1 and not draft
            group, accepted = [int(token.item())], 0
        else:
            assert 1 <= count <= n
            # An already emitted disagreement cannot be repaired. Surface it
            # rather than silently continuing on a non-oracle prefix.
            while True:
                if int(token.item()) != history[count - 1]:
                    previous = next((row for row in self.decision_trace.get(req.request_id, [])
                                     if row['offset'] <= count - 1 < row['offset'] + len(row['committed'])), None)
                    raise RuntimeError(f"Serial target disagrees with previously committed token "
                                       f"at position {count-1} for request {req.request_id}: "
                                       f"committed={history[count-1]}, serial={int(token.item())}, "
                                       f"earlier decision={previous}")
                if count == n:
                    break
                out = self._serial_forward(token, cache, 'catchup')
                cache = out.past_key_values
                token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                count += 1

            group = []
            accepted = 0
            for j in range(len(draft) + 1):
                out = self._serial_forward(token, cache, 'decode')
                cache = out.past_key_values
                token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                count += 1
                ident = int(token.item())
                group.append(ident)
                if j == len(draft) or ident != draft[j]:
                    break
                accepted += 1

        # The serial path's KV is authoritative for every retained position.
        # Overwrite the whole valid slot (not just the temporary draft suffix)
        # so future fast rounds do not inherit stale or approximate KV there.
        length = len(req.prompt_ids) + count - 1
        assert count == n + len(group)
        assert cache.get_seq_length() == length
        assert len(cache.layers) == self.cache.num_layers
        for i, layer in enumerate(cache.layers):
            self.cache.k_cache[i, req.kv_slot_id, :, :length, :].copy_(layer.keys[0, :, :length, :])
            self.cache.v_cache[i, req.kv_slot_id, :, :length, :].copy_(layer.values[0, :, :length, :])
        self.cache.rollback(req.kv_slot_id, length)
        req.reference_cache, req.reference_token, req.reference_count = cache, token, count
        req.last_token = token
        req.speculative_kv = False
        return group, accepted

    def _run_serial_recheck(self, req, draft, group, margins, *, source):
        started = perf_counter()
        self.serial_recheck_rows += 1
        self.serial_guard_sources[source] += 1
        corrected, accepted = self._serial_verify(req, draft)
        self.serial_recheck_wall_ms += (perf_counter() - started) * 1000
        self.serial_changed_groups += int(corrected != group)
        if corrected != group and len(self.serial_corrections) < 16:
            self.serial_corrections.append({
                'request_id': req.request_id, 'output_offset': len(req.output_ids),
                'source': source, 'fast': list(group), 'serial': corrected,
                'margins': [m if math.isfinite(m) else str(m) for m in margins[:len(group)]],
            })
        return corrected, accepted

    def _trace_decision(self, req, draft, group, margins, committed, *, source, serial_checked=False, q1=None):
        self.decision_trace.setdefault(req.request_id, []).append({
            'offset': len(req.output_ids), 'source': source,
            'draft': list(draft), 'fast': list(group), 'committed': list(committed),
            'margins': [m if math.isfinite(m) else str(m) for m in margins[:len(draft)+1]],
            'serial_checked': serial_checked, 'q1_recheck': q1,
        })

    def _maybe_serial_recheck(self, req, draft, group, margins, *, source):
        result = None
        self.guard_checked_rows[source] += 1
        if needs_serial_check(margins, len(group), self.logit_margin):
            result = self._run_serial_recheck(req, draft, group, margins, source=source)
        self._trace_decision(req, draft, group, margins, result[0] if result else group,
                             source=source, serial_checked=result is not None)
        return result

    @torch.inference_mode()
    def _forward(self, input_ids, slots):
        batch_size, q_len = input_ids.shape
        assert batch_size == len(slots)

        self.cache.begin_forward(slots, q_len)

        try:
            position_ids = (self.cache.write_positions)
            uniform_lengths = len(set(self.cache.old_lengths)) == 1
            if (q_len == 1 and uniform_lengths) or all(l == 0 for l in self.cache.old_lengths):
                mask = None
            else:
                mask = self.cache.build_attention_mask()

            attention_mask = {"full_attention": mask}

            outputs = self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_key_values=self.adapter,
                use_cache=True,
                return_dict=True
            )

            self.cache.end_forward()

            return outputs.logits

        except Exception:

            self.cache.abort_forward()

            raise

    @torch.inference_mode()
    def prefill_chunk(
        self,
        request,
        chunk_size=128
    ):

        start = request.prefill_offset

        end = min(
            start + chunk_size,
            len(request.prompt_ids)
        )

        assert start < end

        assert (
            self.cache.get_seq_length(
                request.kv_slot_id
            ) == start
        )

        if getattr(request, "prompt_tensor", None) is None:
            request.prompt_tensor = torch.tensor(
                [request.prompt_ids],
                dtype=torch.long,
                device=self.device
            )
            
        input_ids = request.prompt_tensor[:, start:end]

        logits = self._forward(
            input_ids,
            [request.kv_slot_id]
        )

        request.prefill_offset = end
        if request.prefill_done:
            request.prompt_tensor = None    

        self.prefill_calls += 1
        self.prefill_tokens += end - start

        if not request.prefill_done:

            return None

        next_token = logits[
            :, -1, :
        ].argmax(
            dim=-1,
            keepdim=True
        )

        request.last_token = next_token
        margin = top_two_margin(logits[:, -1, :]).item() if self._guard_enabled('prefill', request) else None
        ident = int(next_token.item())
        if margin is not None:
            corrected = self._maybe_serial_recheck(request, [], [ident], [margin], source='prefill')
            if corrected is not None:
                ident = corrected[0][0]
        return ident

    @torch.inference_mode()
    def decode(self, request):

        return self.decode_batch(
            [request]
        )[0]

    @torch.inference_mode()
    def decode_batch(self, requests):

        if not requests:

            return []

        for req in requests:

            assert req.prefill_done
            assert not req.is_finished

            assert req.last_token is not None

            expected_length = (
                len(req.prompt_ids)
                + req.emitted_count
                - 1
            )

            assert (
                self.cache.get_seq_length(
                    req.kv_slot_id
                ) == expected_length
            )

        # Each last_token is [1, 1].
        # Concatenate into [B, 1].
        input_ids = torch.cat(
            [
                req.last_token
                for req in requests
            ],
            dim=0
        )

        slots = [
            req.kv_slot_id
            for req in requests
        ]

        logits = self._forward(
            input_ids,
            slots
        )

        # [B, vocab_size] -> [B, 1]
        next_tokens = logits[
            :, -1, :
        ].argmax(
            dim=-1,
            keepdim=True
        )
        guarded = [self._guard_enabled('eager-q1', r) for r in requests]
        margins = top_two_margin(logits[:, -1, :]).tolist() if any(guarded) else None

        # One device-to-host transfer.
        token_ids = (
            next_tokens[:, 0]
            .tolist()
        )

        batch_size = len(requests)

        self.decode_calls += 1
        self.decode_tokens += batch_size

        self.decode_batch_histogram[
            batch_size
        ] = (
            self.decode_batch_histogram.get(
                batch_size, 0
            ) + 1
        )

        for i, req in enumerate(requests):

            req.last_token = next_tokens[
                i:i+1
            ]
            if guarded[i]:
                corrected = self._maybe_serial_recheck(req, [], [token_ids[i]], [margins[i]], source='eager-q1')
                if corrected is not None:
                    token_ids[i] = corrected[0][0]

        return token_ids

    @torch.inference_mode()
    def _verify_forward(self, rows, slots, *, guarded):
        """Return stable device predictions, host IDs/margins and physical Q."""
        started = perf_counter()
        verifier = getattr(self, 'graph_verifier', None)
        if verifier is not None and len(rows) >= self.graph_min_batch and len(rows[0]) <= verifier.Q:
            predictions, target_ids, margins = verifier.verify(rows, slots, return_margins=guarded)
            self.graph_verify_calls += 1
            batch = len(rows)
            self.graph_verify_batch_histogram[batch] = self.graph_verify_batch_histogram.get(batch, 0) + 1
            self.graph_verify_wall_ms += (perf_counter() - started) * 1000
            self.graph_verify_physical_tokens += verifier.B * verifier.Q
            self.graph_verify_inactive_tokens += (verifier.B - len(rows)) * verifier.Q
            return predictions, target_ids, margins, verifier.Q
        inputs = torch.tensor(rows, dtype=torch.long, device=self.device)
        logits = self._forward(inputs, slots)
        assert logits.shape[:2] == inputs.shape, "Verification requires every query logit"
        predictions = logits.argmax(dim=-1)
        margins = top_two_margin(logits).tolist() if guarded else None
        target_ids = predictions.tolist()
        self.eager_verify_calls += 1
        batch = len(rows)
        self.eager_verify_batch_histogram[batch] = self.eager_verify_batch_histogram.get(batch, 0) + 1
        self.eager_verify_wall_ms += (perf_counter() - started) * 1000
        return predictions, target_ids, margins, len(rows[0])

    @torch.inference_mode()
    def verify_batch(self, requests, proposals, *, on_group=None):
        """Verify a rectangular batch of linear drafts in one target forward.

        The cache already contains prompt + committed output except last_token.
        Each row is [last_token, *draft, *right_padding]. Causal attention
        makes padding invisible to earlier valid positions. All rows roll back
        to their own committed length before returning host-ready token IDs.
        When on_group is supplied, each group is delivered exactly once as
        soon as finalized; the return value remains in original row order.
        """
        if len(requests) != len(proposals):
            raise ValueError("One proposal sequence is required per request")
        if not requests:
            return []

        drafts = []
        slots = []
        old_lengths = []
        for req, proposal in zip(requests, proposals, strict=True):
            assert req.prefill_done and not req.is_finished
            assert req.last_token is not None and req.emitted_count > 0
            assert len(req.output_ids) == req.emitted_count
            old = self.cache.get_seq_length(req.kv_slot_id)
            assert old == len(req.prompt_ids) + req.emitted_count - 1
            draft = list(proposal[:draft_budget(req.remaining_output)])
            if any(not isinstance(t, int) or not 0 <= t < self.config.vocab_size for t in draft):
                raise ValueError("Draft contains an invalid target token ID")
            drafts.append(draft)
            slots.append(req.kv_slot_id)
            old_lengths.append(old)
        assert len(set(slots)) == len(slots)

        max_k = max(map(len, drafts))
        if max_k == 0:
            groups = [[t] for t in self.decode_batch(requests)]
            if on_group is not None:
                for req, group in zip(requests, groups, strict=True):
                    on_group(req, group)
            return groups

        logical_q = max_k + 1
        assert all(old + logical_q <= self.cache.max_seq_len for old in old_lengths)
        rows = [[req.output_ids[-1], *draft, *([0] * (max_k - len(draft)))]
                for req, draft in zip(requests, drafts, strict=True)]
        predictions, target_ids, margins, q_len = self._verify_forward(
            rows, slots, guarded=self._guard_enabled('padded-verify'))
        candidates = [greedy_commit(draft, target) for draft, target in zip(drafts, target_ids, strict=True)]
        risky = [i for i, (group, _) in enumerate(candidates)
                 if margins is not None and needs_serial_check(margins[i], len(group), self.logit_margin)]
        risky_set = set(risky)
        groups = [None] * len(requests)
        accepted_total = 0

        def finalize(i, corrected=None):
            nonlocal accepted_total
            req, old = requests[i], old_lengths[i]
            committed, accepted = candidates[i] if corrected is None else corrected
            assert groups[i] is None
            assert 1 <= len(committed) <= min(8, req.remaining_output)
            if corrected is None:
                self.cache.rollback(slots[i], old + len(committed))
                req.last_token = predictions[i:i+1, accepted:accepted+1]
                req.speculative_kv = True
            else:
                assert self.cache.get_seq_length(slots[i]) == old + len(committed)
            groups[i] = committed
            accepted_total += accepted
            if on_group is not None:
                # May finish/release the slot. Never touch req's cache after this.
                on_group(req, committed)

        def fast(i):
            req, draft = requests[i], drafts[i]
            committed, _ = candidates[i]
            corrected = None
            if margins is not None:
                corrected = self._maybe_serial_recheck(req, draft, committed, margins[i], source='padded-verify')
            finalize(i, corrected)

        # The scheduler's early callback exposes confident rows before any
        # extra GPU work. The legacy (no callback) path retains its old order.
        if on_group is not None:
            for i in range(len(requests)):
                if i not in risky_set:
                    fast(i)
                    if risky:
                        self.early_emit_groups += 1
                        self.early_emit_tokens += len(groups[i])

        q1_results = {}
        if risky and self.guard_fallback == 'q1-serial':
            for i in risky:
                self.cache.rollback(slots[i], old_lengths[i])
            started = perf_counter()
            ids, gaps = self._raw_q1_recheck([requests[i] for i in risky])
            self.q1_recheck_wall_ms += (perf_counter() - started) * 1000
            self.q1_recheck_calls += 1
            self.q1_recheck_rows += len(risky)
            q1_results = dict(zip(risky, zip(ids, gaps, strict=True), strict=True))

        def escalates(i):
            token, gap = q1_results[i]
            return not q1_resolves(candidates[i][0][0], token, gap, self.logit_margin)

        pending = [i for i, group in enumerate(groups) if group is None]
        if on_group is not None:
            # All Stage A-resolved rows are host-ready before the first Stage B.
            pending.sort(key=lambda i: i not in q1_results or escalates(i))
        for i in pending:
            if i not in q1_results:
                fast(i)
                continue
            req, draft = requests[i], drafts[i]
            committed, _ = candidates[i]
            token, gap = q1_results[i]
            self.guard_checked_rows['padded-verify'] += 1
            self.q1_recheck_changed_first += int(token != committed[0])
            serial_checked = escalates(i)
            if serial_checked:
                self.q1_recheck_escalated_rows += 1
                corrected = self._run_serial_recheck(req, [], [token], [gap], source='padded-verify')
            else:
                self.q1_recheck_resolved_rows += 1
                corrected = ([token], 0)
            self._trace_decision(req, draft, committed, margins[i], corrected[0],
                                 source='padded-verify', serial_checked=serial_checked,
                                 q1={'token': token, 'margin': gap if math.isfinite(gap) else str(gap)})
            finalize(i, corrected)

        b = len(requests)
        proposed_total = sum(map(len, drafts))
        committed_total = sum(map(len, groups))
        self.decode_calls += 1
        self.decode_tokens += committed_total
        self.decode_batch_histogram[b] = self.decode_batch_histogram.get(b, 0) + 1
        self.verify_calls += 1
        self.verify_q_histogram[logical_q] = self.verify_q_histogram.get(logical_q, 0) + 1
        self.verify_physical_q_histogram[q_len] = self.verify_physical_q_histogram.get(q_len, 0) + 1
        self.verify_input_tokens += b * q_len
        self.verify_proposed_tokens += proposed_total
        self.verify_accepted_tokens += accepted_total
        self.verify_committed_tokens += committed_total
        self.verify_padding_tokens += b * (q_len - 1) - proposed_total
        self.verify_rolled_back_positions += b * q_len - committed_total
        return groups

    def get_stats(self):

        mean_batch_size = (
            sum(b * count for b, count in self.decode_batch_histogram.items())
            / max(1, self.decode_calls)
        )

        return {
            "prefill_calls": self.prefill_calls,

            "prefill_tokens": self.prefill_tokens,

            "decode_calls": self.decode_calls,

            "decode_tokens": self.decode_tokens,

            "mean_decode_batch_size":
                mean_batch_size,

            "decode_batch_histogram":
                dict(self.decode_batch_histogram),

            "verify_calls": self.verify_calls,
            "graph_verify_calls": self.graph_verify_calls,
            "eager_verify_calls": self.eager_verify_calls,
            "graph_verify_batch_histogram": dict(self.graph_verify_batch_histogram),
            "eager_verify_batch_histogram": dict(self.eager_verify_batch_histogram),
            "graph_verify_wall_ms": self.graph_verify_wall_ms,
            "eager_verify_wall_ms": self.eager_verify_wall_ms,
            "graph_verify_physical_tokens": self.graph_verify_physical_tokens,
            "graph_verify_inactive_tokens": self.graph_verify_inactive_tokens,
            "verify_physical_q_histogram": dict(self.verify_physical_q_histogram),
            "early_emit_groups": self.early_emit_groups,
            "early_emit_tokens": self.early_emit_tokens,
            "verify_q_histogram": dict(self.verify_q_histogram),
            "verify_input_tokens": self.verify_input_tokens,
            "verify_proposed_tokens": self.verify_proposed_tokens,
            "verify_accepted_tokens": self.verify_accepted_tokens,
            "verify_committed_tokens": self.verify_committed_tokens,
            "verify_padding_tokens": self.verify_padding_tokens,
            "verify_rolled_back_positions": self.verify_rolled_back_positions,
            "draft_acceptance_rate": self.verify_accepted_tokens / max(1, self.verify_proposed_tokens),
            "decode_tokens_per_target_forward": self.decode_tokens / max(1, self.decode_calls + self.q1_recheck_calls + self.serial_target_calls),
            "fast_decode_tokens_per_forward": self.decode_tokens / max(1, self.decode_calls),
            "logit_margin": self.logit_margin,
            "guard_scope": self.guard_scope,
            "guard_fallback": self.guard_fallback,
            "guard_checked_rows": dict(self.guard_checked_rows),
            "serial_guard_sources": dict(self.serial_guard_sources),
            "q1_recheck_calls": self.q1_recheck_calls,
            "q1_recheck_rows": self.q1_recheck_rows,
            "q1_recheck_resolved_rows": self.q1_recheck_resolved_rows,
            "q1_recheck_escalated_rows": self.q1_recheck_escalated_rows,
            "q1_recheck_changed_first": self.q1_recheck_changed_first,
            "q1_recheck_wall_ms": self.q1_recheck_wall_ms,
            "serial_recheck_wall_ms": self.serial_recheck_wall_ms,
            "serial_recheck_rows": self.serial_recheck_rows,
            "serial_changed_groups": self.serial_changed_groups,
            "serial_target_calls": self.serial_target_calls,
            "serial_prefill_calls": self.serial_prefill_calls,
            "serial_catchup_calls": self.serial_catchup_calls,
            "serial_decode_calls": self.serial_decode_calls,
            "serial_corrections": list(self.serial_corrections),
            "total_target_forwards": self.prefill_calls + self.decode_calls + self.q1_recheck_calls + self.serial_target_calls,

            "static_cache_mib":
                self.cache.allocated_mib
        }
