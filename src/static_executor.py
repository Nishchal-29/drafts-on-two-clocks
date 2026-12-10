import torch
from src.kv_cache import StaticKVCacheManager, SlotCacheAdapter

class StaticModelExecutor:

    def __init__(self, context):

        self.model = context.target
        self.device = context.device
        self.config = self.model.config

        assert all(
            t == "full_attention"
            for t in self.config.layer_types
        ), "Sliding attention is not supported"

        self.cache = StaticKVCacheManager(
            config=self.config,
            max_active=context.max_active,
            max_seq_len=832,
            dtype=next(
                self.model.parameters()
            ).dtype,
            device=self.device
        )

        self.adapter = SlotCacheAdapter(
            self.cache
        )

        self.prefill_calls = 0
        self.prefill_tokens = 0

        self.decode_calls = 0
        self.decode_tokens = 0

        self.decode_batch_histogram = {}

    @torch.inference_mode()
    def _forward(self, input_ids, slots):

        batch_size, q_len = input_ids.shape

        assert batch_size == len(slots)

        self.cache.begin_forward(
            slots,
            q_len
        )

        try:

            position_ids = (
                self.cache.write_positions
            )

            mask = self.cache.build_attention_mask()

            # Match the usual unmasked SDPA path
            # when every key is valid and Q=1.
            #
            # Also allow the standard causal path
            # for a fresh, unpadded prompt.

            uniform_lengths = (
                len(set(
                    self.cache.old_lengths
                )) == 1
            )

            if q_len == 1 and uniform_lengths:

                mask = None

            elif all(
                length == 0
                for length
                in self.cache.old_lengths
            ):

                mask = None

            attention_mask = {
                "full_attention": mask
            }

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

        input_ids = torch.tensor(
            [request.prompt_ids[start:end]],
            dtype=torch.long,
            device=self.device
        )

        logits = self._forward(
            input_ids,
            [request.kv_slot_id]
        )

        request.prefill_offset = end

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

        return int(next_token.item())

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

        return token_ids

    def get_stats(self):

        mean_batch_size = (
            self.decode_tokens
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

            "static_cache_mib":
                self.cache.allocated_mib
        }