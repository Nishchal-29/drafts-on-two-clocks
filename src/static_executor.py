import math
import torch
from src.kv_cache import StaticKVCacheManager, SlotCacheAdapter
from src.speculative.verification import draft_budget, greedy_commit, needs_serial_check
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
        self.verify_q_histogram = {}
        self.verify_input_tokens = 0
        self.verify_proposed_tokens = 0
        self.verify_accepted_tokens = 0
        self.verify_committed_tokens = 0
        self.verify_padding_tokens = 0
        self.verify_rolled_back_positions = 0
        # Disabled for existing Phase A/B/C. Phase D enables the guard.
        self.logit_margin = None
        self.serial_recheck_rows = 0
        self.serial_changed_groups = 0
        self.serial_target_calls = 0
        self.serial_prefill_calls = 0
        self.serial_catchup_calls = 0
        self.serial_decode_calls = 0
        self.serial_corrections = []
        self.decision_trace = {}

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
        return group, accepted

    def _maybe_serial_recheck(self, req, draft, group, margins, *, source):
        result = None
        if needs_serial_check(margins, len(group), self.logit_margin):
            self.serial_recheck_rows += 1
            corrected, accepted = self._serial_verify(req, draft)
            self.serial_changed_groups += int(corrected != group)
            if corrected != group and len(self.serial_corrections) < 16:
                self.serial_corrections.append({
                    'request_id': req.request_id, 'output_offset': len(req.output_ids),
                    'fast': list(group), 'serial': corrected,
                    'margins': [m if math.isfinite(m) else str(m) for m in margins[:len(group)]],
                })
            result = corrected, accepted
        # Host-only per-replay diagnostic, no extra GPU synchronization. Kept
        # out of normal result JSON except when a mismatch needs explanation.
        self.decision_trace.setdefault(req.request_id, []).append({
            'offset': len(req.output_ids), 'source': source,
            'draft': list(draft), 'fast': list(group),
            'committed': list(result[0] if result is not None else group),
            'margins': [m if math.isfinite(m) else str(m) for m in margins[:len(draft)+1]],
            'serial_checked': result is not None,
        })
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
        margin = top_two_margin(logits[:, -1, :]).item() if self.logit_margin is not None else None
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
        margins = (top_two_margin(logits[:, -1, :]).tolist()
                   if self.logit_margin is not None else None)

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
            if margins is not None:
                corrected = self._maybe_serial_recheck(req, [], [token_ids[i]], [margins[i]], source='eager-q1')
                if corrected is not None:
                    token_ids[i] = corrected[0][0]

        return token_ids

    @torch.inference_mode()
    def verify_batch(self, requests, proposals):
        """Verify a rectangular batch of linear drafts in one target forward.

        The cache already contains prompt + committed output except last_token.
        Each row is [last_token, *draft, *right_padding]. Causal attention
        makes padding invisible to earlier valid positions. All rows roll back
        to their own committed length before returning host-ready token IDs.
        The caller must commit each returned group exactly once.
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
            # Virtual dispatch to SimpleLeanExecutor preserves its Q=1 graph.
            return [[t] for t in self.decode_batch(requests)]

        q_len = max_k + 1
        assert all(old + q_len <= self.cache.max_seq_len for old in old_lengths)
        # Token 0 is a valid dummy ID, including for models where EOS is special.
        # Only logits at positions <= each row's actual K are ever consumed.
        rows = [[req.output_ids[-1], *draft, *([0] * (max_k - len(draft)))]
                for req, draft in zip(requests, drafts, strict=True)]
        inputs = torch.tensor(rows, dtype=torch.long, device=self.device)
        logits = self._forward(inputs, slots)
        assert logits.shape[:2] == inputs.shape, "Verification requires every query logit"
        predictions = logits.argmax(dim=-1)
        margins = top_two_margin(logits).tolist() if self.logit_margin is not None else None
        del logits
        # Single device-to-host transfer; argmax chooses the first (lowest) ID on ties.
        target_ids = predictions.tolist()

        groups = []
        accepted_total = 0
        for i, (req, draft, old, target) in enumerate(zip(requests, drafts, old_lengths, target_ids, strict=True)):
            committed, accepted = greedy_commit(draft, target)
            corrected = (self._maybe_serial_recheck(req, draft, committed, margins[i], source='padded-verify')
                         if margins is not None else None)
            if corrected is not None:
                committed, accepted = corrected
            assert 1 <= len(committed) <= min(8, req.remaining_output)
            # Keep old prefix, last input token and accepted drafts. The last
            # newly emitted (correction/bonus) token is *not* written to KV yet.
            if corrected is None:
                self.cache.rollback(req.kv_slot_id, old + len(committed))
                req.last_token = predictions[i:i+1, accepted:accepted+1]
            else:
                assert self.cache.get_seq_length(req.kv_slot_id) == old + len(committed)
            groups.append(committed)
            accepted_total += accepted

        b = len(requests)
        proposed_total = sum(map(len, drafts))
        committed_total = sum(map(len, groups))
        self.decode_calls += 1
        self.decode_tokens += committed_total
        self.decode_batch_histogram[b] = self.decode_batch_histogram.get(b, 0) + 1
        self.verify_calls += 1
        self.verify_q_histogram[q_len] = self.verify_q_histogram.get(q_len, 0) + 1
        self.verify_input_tokens += b * q_len
        self.verify_proposed_tokens += proposed_total
        self.verify_accepted_tokens += accepted_total
        self.verify_committed_tokens += committed_total
        self.verify_padding_tokens += b * max_k - proposed_total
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
            "verify_q_histogram": dict(self.verify_q_histogram),
            "verify_input_tokens": self.verify_input_tokens,
            "verify_proposed_tokens": self.verify_proposed_tokens,
            "verify_accepted_tokens": self.verify_accepted_tokens,
            "verify_committed_tokens": self.verify_committed_tokens,
            "verify_padding_tokens": self.verify_padding_tokens,
            "verify_rolled_back_positions": self.verify_rolled_back_positions,
            "draft_acceptance_rate": self.verify_accepted_tokens / max(1, self.verify_proposed_tokens),
            "decode_tokens_per_target_forward": self.decode_tokens / max(1, self.decode_calls + self.serial_target_calls),
            "fast_decode_tokens_per_forward": self.decode_tokens / max(1, self.decode_calls),
            "logit_margin": self.logit_margin,
            "serial_recheck_rows": self.serial_recheck_rows,
            "serial_changed_groups": self.serial_changed_groups,
            "serial_target_calls": self.serial_target_calls,
            "serial_prefill_calls": self.serial_prefill_calls,
            "serial_catchup_calls": self.serial_catchup_calls,
            "serial_decode_calls": self.serial_decode_calls,
            "serial_corrections": list(self.serial_corrections),
            "total_target_forwards": self.prefill_calls + self.decode_calls + self.serial_target_calls,

            "static_cache_mib":
                self.cache.allocated_mib
        }
